"""
Kafka → Consumer → Process → Output

Pipeline:
  1. Consume từ Kafka topic 'patients-data'
  2. Alert detection (rule-based: spo2, heart_rate, temperature)
  3. ML inference  (RandomForest predict icu_admission)
  4. Windowed vitals aggregation (1 phút, 5 phút)
  5. Output: console log + SQLite + MLflow metrics + Redis + Parquet
"""
import json
import logging
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime

import mlflow
from kafka import KafkaConsumer
from monitoring import DriftMonitor
from storage_layer import RedisStore, ParquetStore, PostgreSQLStore
import ts_features as tsf

# ── Config ────────────────────────────────────────────────────────────────────
BOOTSTRAP_SERVERS = "127.0.0.1:9092"
TOPIC             = "patients-data"
DB_FILE           = "patients_stream.db"
MLFLOW_URI        = "http://localhost:5000"
MODEL_NAME        = "icu-admission-lgbm"   # LightGBM model
MODEL_STAGE       = "latest"

WINDOW_1MIN  = 60
WINDOW_5MIN  = 300
STATS_EVERY  = 100

ALERT_RULES = [
    ("SUY HÔ HẤP",     "spo2",        lambda v: v < 90),
    ("NHỊP TIM NHANH", "heart_rate",  lambda v: v > 120),
    ("NHỊP TIM CHẬM",  "heart_rate",  lambda v: v < 40),
    ("SỐT CAO",        "temperature", lambda v: v > 39),
]

# Dùng ALL_FEATURES từ ts_features (42 features)
FEATURES = tsf.ALL_FEATURES

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ── Database ──────────────────────────────────────────────────────────────────

def init_db(db_file: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_file, check_same_thread=False)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS patients (
            subject_id    TEXT PRIMARY KEY,
            gender        TEXT,
            age           REAL,
            heart_rate    REAL,
            spo2          REAL,
            temperature   REAL,
            icu_pred      INTEGER,
            icu_prob      REAL,
            icu_actual    INTEGER,
            processed_at  TEXT
        );
        CREATE TABLE IF NOT EXISTS alerts (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            subject_id  TEXT,
            alert_type  TEXT,
            value       REAL,
            fired_at    TEXT
        );
        CREATE TABLE IF NOT EXISTS window_stats (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            window_sec    INTEGER,
            window_start  TEXT,
            window_end    TEXT,
            patient_count INTEGER,
            avg_hr        REAL, max_hr REAL, min_hr REAL,
            avg_spo2      REAL, max_spo2 REAL, min_spo2 REAL,
            avg_temp      REAL, max_temp REAL, min_temp REAL,
            icu_pred_rate REAL,
            computed_at   TEXT
        );
    """)
    conn.commit()
    return conn


# ── Alert Detection ───────────────────────────────────────────────────────────

def detect_alerts(record: dict, conn: sqlite3.Connection) -> list:
    fired = []
    sid   = record.get("subject_id", "?")
    for alert_type, field, condition in ALERT_RULES:
        value = _float(record.get(field))
        if value is not None and condition(value):
            fired.append({"alert_type": alert_type, "field": field, "value": value})
            conn.execute(
                "INSERT INTO alerts (subject_id, alert_type, value, fired_at) VALUES (?,?,?,?)",
                (sid, alert_type, value, datetime.utcnow().isoformat()),
            )
    if fired:
        conn.commit()
    return fired


# ── Windowed Aggregation ──────────────────────────────────────────────────────

class WindowBuffer:
    def __init__(self, window_sec: int, conn: sqlite3.Connection):
        self.window_sec    = window_sec
        self.conn          = conn
        self._buf          = deque()   # (ts, vitals_dict)
        self._lock         = threading.Lock()
        self._window_start = time.time()

    def add(self, record: dict):
        now = time.time()
        vitals = {
            f: _float(record.get(f))
            for f in ("heart_rate", "spo2", "temperature", "icu_pred")
        }
        with self._lock:
            self._buf.append((now, vitals))
            self._evict(now)
            if now - self._window_start >= self.window_sec:
                self._flush(now)
                self._window_start = now

    def _evict(self, now):
        cutoff = now - self.window_sec
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()

    def _flush(self, now):
        if not self._buf:
            return

        def stats(field):
            vals = [v[field] for _, v in self._buf if v.get(field) is not None]
            if not vals:
                return None, None, None
            return sum(vals)/len(vals), max(vals), min(vals)

        avg_hr,   max_hr,   min_hr   = stats("heart_rate")
        avg_spo2, max_spo2, min_spo2 = stats("spo2")
        avg_temp, max_temp, min_temp = stats("temperature")

        preds     = [v["icu_pred"] for _, v in self._buf if v.get("icu_pred") is not None]
        icu_rate  = sum(preds) / len(preds) if preds else None

        win_start = datetime.utcfromtimestamp(self._window_start).isoformat()
        win_end   = datetime.utcfromtimestamp(now).isoformat()
        n         = len(self._buf)

        self.conn.execute("""
            INSERT INTO window_stats
            (window_sec, window_start, window_end, patient_count,
             avg_hr, max_hr, min_hr, avg_spo2, max_spo2, min_spo2,
             avg_temp, max_temp, min_temp, icu_pred_rate, computed_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            self.window_sec, win_start, win_end, n,
            avg_hr, max_hr, min_hr,
            avg_spo2, max_spo2, min_spo2,
            avg_temp, max_temp, min_temp,
            icu_rate, datetime.utcnow().isoformat(),
        ))
        self.conn.commit()

        # Log metrics lên MLflow
        label = f"{self.window_sec // 60}min"
        step  = int(now)
        if avg_hr   is not None: mlflow.log_metric(f"avg_hr_{label}",   avg_hr,   step=step)
        if avg_spo2 is not None: mlflow.log_metric(f"avg_spo2_{label}", avg_spo2, step=step)
        if avg_temp is not None: mlflow.log_metric(f"avg_temp_{label}", avg_temp, step=step)
        if icu_rate is not None: mlflow.log_metric(f"icu_rate_{label}", icu_rate, step=step)

        logger.info(
            f"[WINDOW {label}] n={n} | "
            f"HR={avg_hr:.1f} | SpO2={avg_spo2:.1f} | Temp={avg_temp:.1f} | "
            f"ICU-pred-rate={icu_rate:.1%}"
        )


# ── Patient History Buffer ────────────────────────────────────────────────────

class PatientHistoryBuffer:
    """
    Lưu lịch sử readings per patient trong memory.
    Dùng cho time-series feature engineering (delta, mean, min, max, range).
    """
    def __init__(self, window_size: int = tsf.HISTORY_SIZE):
        self._buf: dict[str, deque] = {}
        self._window = window_size

    def get_history_then_add(self, subject_id: str, record: dict) -> list[dict]:
        """
        Trả về history (TRƯỚC khi add record hiện tại).
        Sau đó mới thêm record hiện tại vào buffer.
        """
        if subject_id not in self._buf:
            self._buf[subject_id] = deque(maxlen=self._window)
        history = list(self._buf[subject_id])
        self._buf[subject_id].append(record)
        return history

    def size(self) -> int:
        return len(self._buf)


# ── ML Model Loader ───────────────────────────────────────────────────────────

def load_model(mlflow_uri: str, model_name: str):
    mlflow.set_tracking_uri(mlflow_uri)
    try:
        model = mlflow.sklearn.load_model(f"models:/{model_name}/{MODEL_STAGE}")
        logger.info(f"Model loaded: {model_name} [{MODEL_STAGE}]")
        return model
    except Exception as e:
        logger.warning(f"Cannot load MLflow model ({e}). Running rule-based only.")
        return None


def predict(model, record: dict, history: list[dict]) -> tuple[int | None, float | None]:
    """
    Dự đoán ICU admission dùng 42 time-series features.
    history: list readings trước đó của bệnh nhân (có thể rỗng).
    """
    if model is None:
        return None, None
    try:
        features = tsf.compute(record, history)
        row = tsf.to_dataframe(features)
        pred  = int(model.predict(row)[0])
        proba = float(model.predict_proba(row)[0][1])
        return pred, proba
    except Exception as e:
        logger.error(f"Predict error: {e}")
        return None, None


# ── Stream Processor ──────────────────────────────────────────────────────────

class StreamProcessor:
    def __init__(self):
        self.conn    = init_db(DB_FILE)
        self.model   = load_model(MLFLOW_URI, MODEL_NAME)
        self.redis   = RedisStore()
        self.parquet = ParquetStore()
        self.postgres = PostgreSQLStore()
        self.drift   = DriftMonitor()

        self.win1  = WindowBuffer(WINDOW_1MIN, self.conn)
        self.win5  = WindowBuffer(WINDOW_5MIN, self.conn)

        self.consumer = KafkaConsumer(
            bootstrap_servers=BOOTSTRAP_SERVERS,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            auto_offset_reset="latest",
            group_id=f"ml-stream-{datetime.utcnow():%Y%m%d-%H%M%S}",
        )
        # Seek tới offset lưu lúc push
        from kafka import TopicPartition
        tp = TopicPartition(TOPIC, 0)
        self.consumer.assign([tp])
        try:
            with open(".last_push_offset") as f:
                start_offset = int(f.read().strip())
            self.consumer.seek(tp, start_offset)
            logger.info(f"Seeking to offset {start_offset}")
        except FileNotFoundError:
            self.consumer.seek_to_end(tp)
            logger.warning("No offset file found, starting from latest")

        # MLflow run cho streaming session
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("patient-stream-monitoring")
        self._run = mlflow.start_run(run_name=f"stream-{datetime.utcnow():%Y%m%d-%H%M%S}")

        self.total       = 0
        self.alert_count = 0
        self.icu_count   = 0
        self.history_buf = PatientHistoryBuffer()
        logger.info("StreamProcessor ready")

    def _process(self, record: dict):
        sid = record.get("subject_id", "?")

        # 1. Lấy lịch sử bệnh nhân → tính time-series features → predict
        history = self.history_buf.get_history_then_add(sid, record)
        icu_pred, icu_prob = predict(self.model, record, history)
        record["icu_pred"] = icu_pred

        if icu_pred == 1:
            self.icu_count += 1
            logger.warning(
                f"[ICU-RISK] patient={sid} | prob={icu_prob:.2%} | "
                f"HR={record.get('heart_rate')} SpO2={record.get('spo2')}"
            )

        # 2. Rule-based alerts
        alerts = detect_alerts(record, self.conn)
        alert_types = []
        for a in alerts:
            is_new = self.redis.add_alert(sid, a["alert_type"], a["value"])
            if is_new:
                self.alert_count += 1
                alert_types.append(a["alert_type"])
                logger.warning(
                    f"[ALERT] [{a['alert_type']}] patient={sid} | "
                    f"{a['field']}={a['value']}"
                )

        # 3. Redis: Online Feature Store + vitals cache + top risk
        record["icu_prob"] = icu_prob
        gender_enc = 1 if str(record.get("gender", "")).upper() == "M" else 0
        self.redis.set_features(sid, {
            "age":               _float(record.get("age"))              or 0,
            "bmi":               _float(record.get("bmi"))              or 0,
            "heart_rate":        _float(record.get("heart_rate"))       or 0,
            "respiratory_rate":  _float(record.get("respiratory_rate")) or 0,
            "spo2":              _float(record.get("spo2"))             or 0,
            "temperature":       _float(record.get("temperature"))      or 0,
            "systolic_bp":       _float(record.get("systolic_bp"))      or 0,
            "wbc":               _float(record.get("wbc"))              or 0,
            "hemoglobin":        _float(record.get("hemoglobin"))       or 0,
            "creatinine":        _float(record.get("creatinine"))       or 0,
            "lactate":           _float(record.get("lactate"))          or 0,
            "platelets":         _float(record.get("platelets"))        or 0,
            "gender_enc":        gender_enc,
        }, icu_pred, icu_prob)
        self.redis.set_vitals(record)
        if icu_prob is not None:
            self.redis.update_top_risk(sid, icu_prob)
        self.redis.increment("total_processed")
        if alert_types:
            self.redis.increment("total_alerts", len(alert_types))
        if icu_pred == 1:
            self.redis.increment("total_icu_risk")

        # 4. Save to DB
        self.conn.execute("""
            INSERT OR REPLACE INTO patients
            (subject_id, gender, age, heart_rate, spo2, temperature,
             icu_pred, icu_prob, icu_actual, processed_at)
            VALUES (?,?,?,?,?,?,?,?,?,?)
        """, (
            sid,
            record.get("gender"),
            _float(record.get("age")),
            _float(record.get("heart_rate")),
            _float(record.get("spo2")),
            _float(record.get("temperature")),
            icu_pred, icu_prob,
            _int(record.get("icu_admission")),
            datetime.utcnow().isoformat(),
        ))
        self.conn.commit()

        # 5. Parquet + PostgreSQL Offline Store
        self.parquet.add(record, alert_types, icu_pred, icu_prob)
        self.postgres.add(record, alert_types, icu_pred, icu_prob)

        # 6. Drift monitoring (tự động check sau mỗi 200 records)
        self.drift.add(record)

        # 7. Windowed aggregation
        self.win1.add(record)
        self.win5.add(record)

        # 8. Periodic MLflow metrics
        self.total += 1
        if self.total % STATS_EVERY == 0:
            mlflow.log_metric("total_processed", self.total,       step=self.total)
            mlflow.log_metric("alert_count",     self.alert_count, step=self.total)
            mlflow.log_metric("icu_pred_count",  self.icu_count,   step=self.total)
            logger.info(
                f"[STATS] processed={self.total} | "
                f"alerts={self.alert_count} | icu_risk={self.icu_count}"
            )

    def run(self):
        logger.info("Listening for messages... (Ctrl+C to stop)")
        try:
            for msg in self.consumer:
                self._process(msg.value)
        except KeyboardInterrupt:
            logger.info("Stopped by user")
        finally:
            mlflow.log_metric("final_total",      self.total)
            mlflow.log_metric("final_alerts",     self.alert_count)
            mlflow.log_metric("final_icu_preds",  self.icu_count)
            mlflow.end_run()
            self.parquet.flush()
            self.postgres.close()
            self.consumer.close()
            self.conn.close()
            logger.info(f"[DONE] total={self.total} | alerts={self.alert_count} | icu_risk={self.icu_count}")


def _float(val):
    try:    return float(val)
    except: return None

def _int(val):
    try:    return int(val)
    except: return None


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    StreamProcessor().run()
