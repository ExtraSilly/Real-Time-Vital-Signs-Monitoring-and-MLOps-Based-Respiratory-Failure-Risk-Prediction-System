"""
Storage layer cho streaming pipeline:
  - RedisStore      : Online Feature Store (full features) + cache vitals + alert dedup + top-risk
  - ParquetStore    : Offline store — flush batch records sang file Parquet theo ngày
  - PostgreSQLStore : Offline store — insert batches vào PostgreSQL (thay thế BigQuery)
"""
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import redis

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
REDIS_HOST      = "localhost"
REDIS_PORT      = 6379
PARQUET_DIR     = "output/parquet_output"
PARQUET_FLUSH   = 500          # flush sang file sau mỗi N records
ALERT_TTL_SEC   = 3600         # alert sống trong Redis 1 giờ
VITALS_TTL_SEC  = 300          # cache vitals 5 phút
FEATURE_TTL_SEC = 1800         # Online Feature Store TTL 30 phút
FEATURE_VERSION = "v1"         # schema version cho feature key

# Features dùng cho ML model (phải khớp với train_model.py)
ONLINE_FEATURE_SCHEMA = [
    "age", "bmi", "heart_rate", "respiratory_rate", "spo2",
    "temperature", "systolic_bp", "wbc", "hemoglobin",
    "creatinine", "lactate", "platelets", "gender_enc",
]


# ══════════════════════════════════════════════════════════════════════════════
# Redis Store
# ══════════════════════════════════════════════════════════════════════════════

class RedisStore:
    """
    Cấu trúc key trong Redis:
      patient:features:{v1}:{subject_id} → HASH  Online Feature Store - đủ 13 features (TTL 30 phút)
      patient:vitals:{subject_id}        → HASH  vitals realtime nhanh (TTL 5 phút)
      patient:alert:{subject_id}:{type}  → STRING dedup key (TTL 1 giờ)
      stream:stats                       → HASH  tổng counter toàn session
      stream:top_risk                    → ZSET  top bệnh nhân nguy hiểm (score = icu_prob)
      stream:alert_log                   → LIST  log 100 alert gần nhất
    """

    def __init__(self, host: str = REDIS_HOST, port: int = REDIS_PORT):
        self._r = redis.Redis(host=host, port=port, decode_responses=True)
        try:
            self._r.ping()
            logger.info(f"Redis connected: {host}:{port}")
        except redis.ConnectionError as e:
            logger.error(f"Redis connection failed: {e}")
            raise

    # ── Online Feature Store ──────────────────────────────────────────────────

    def set_features(self, subject_id: str, features: dict, icu_pred, icu_prob):
        """Lưu đủ 13 ML features + prediction vào Redis để serve model realtime."""
        key = f"patient:features:{FEATURE_VERSION}:{subject_id}"
        data = {f: str(features.get(f, "")) for f in ONLINE_FEATURE_SCHEMA}
        data["icu_pred"]    = str(icu_pred) if icu_pred is not None else ""
        data["icu_prob"]    = str(icu_prob) if icu_prob is not None else ""
        data["feature_ver"] = FEATURE_VERSION
        data["written_at"]  = datetime.now(timezone.utc).isoformat()
        self._r.hset(key, mapping=data)
        self._r.expire(key, FEATURE_TTL_SEC)

    def get_features(self, subject_id: str) -> dict:
        """Retrieve đủ features để serve model (Online Feature Store lookup)."""
        key = f"patient:features:{FEATURE_VERSION}:{subject_id}"
        raw = self._r.hgetall(key)
        if not raw:
            return {}
        # Cast số về float
        result = {}
        for f in ONLINE_FEATURE_SCHEMA:
            try:
                result[f] = float(raw[f]) if raw.get(f) not in (None, "") else None
            except (ValueError, TypeError):
                result[f] = None
        result["icu_pred"]    = int(raw["icu_pred"])   if raw.get("icu_pred")   not in (None, "") else None
        result["icu_prob"]    = float(raw["icu_prob"]) if raw.get("icu_prob")   not in (None, "") else None
        result["feature_ver"] = raw.get("feature_ver")
        result["written_at"]  = raw.get("written_at")
        return result

    # ── Vitals cache ──────────────────────────────────────────────────────────

    def set_vitals(self, record: dict):
        sid = str(record.get("subject_id", "unknown"))
        key = f"patient:vitals:{sid}"
        data = {
            "heart_rate":  str(record.get("heart_rate",  "")),
            "spo2":        str(record.get("spo2",        "")),
            "temperature": str(record.get("temperature", "")),
            "icu_pred":    str(record.get("icu_pred",    "")),
            "icu_prob":    str(record.get("icu_prob",    "")),
            "updated_at":  datetime.now(timezone.utc).isoformat(),
        }
        self._r.hset(key, mapping=data)
        self._r.expire(key, VITALS_TTL_SEC)

    def get_vitals(self, subject_id: str) -> dict:
        return self._r.hgetall(f"patient:vitals:{subject_id}")

    # ── Alert dedup & log ─────────────────────────────────────────────────────

    def add_alert(self, subject_id: str, alert_type: str, value: float) -> bool:
        """Return True nếu alert này chưa được fire trong TTL (tránh spam)."""
        dedup_key = f"patient:alert:{subject_id}:{alert_type}"
        if self._r.exists(dedup_key):
            return False   # đã có alert này rồi

        # Đánh dấu dedup
        self._r.set(dedup_key, "1", ex=ALERT_TTL_SEC)

        # Lưu vào alert log (giữ 100 gần nhất)
        entry = json.dumps({
            "subject_id": subject_id,
            "alert_type": alert_type,
            "value":      value,
            "fired_at":   datetime.now(timezone.utc).isoformat(),
        })
        self._r.lpush("stream:alert_log", entry)
        self._r.ltrim("stream:alert_log", 0, 99)
        return True

    def get_recent_alerts(self, n: int = 20) -> list[dict]:
        return [json.loads(x) for x in self._r.lrange("stream:alert_log", 0, n - 1)]

    # ── Top risk patients ─────────────────────────────────────────────────────

    def update_top_risk(self, subject_id: str, icu_prob: float):
        """Sorted set — score = icu_prob, giữ top 50."""
        self._r.zadd("stream:top_risk", {str(subject_id): icu_prob})
        # Giữ top 50
        self._r.zremrangebyrank("stream:top_risk", 0, -51)

    def get_top_risk(self, n: int = 10) -> list[tuple[str, float]]:
        return self._r.zrevrange("stream:top_risk", 0, n - 1, withscores=True)

    # ── Session stats ─────────────────────────────────────────────────────────

    def increment(self, field: str, amount: int = 1):
        self._r.hincrby("stream:stats", field, amount)

    def get_stats(self) -> dict:
        return self._r.hgetall("stream:stats")

    def reset_stats(self):
        self._r.delete("stream:stats")


# ══════════════════════════════════════════════════════════════════════════════
# Parquet Store
# ══════════════════════════════════════════════════════════════════════════════

PARQUET_SCHEMA = [
    "subject_id", "gender", "age", "bmi",
    "heart_rate", "respiratory_rate", "spo2", "temperature", "systolic_bp",
    "wbc", "hemoglobin", "creatinine", "lactate", "platelets",
    "icu_pred", "icu_prob", "icu_actual",
    "alert_types",
    "processed_at",
]


class ParquetStore:
    """
    Gom records vào buffer, flush ra file Parquet mỗi PARQUET_FLUSH records.
    File được tổ chức theo ngày:
      parquet_output/
        date=2026-03-20/
          batch_000001.parquet
          batch_000002.parquet
    """

    def __init__(self, output_dir: str = PARQUET_DIR, flush_every: int = PARQUET_FLUSH):
        self._dir        = Path(output_dir)
        self._flush_every = flush_every
        self._buffer: list[dict] = []
        self._batch_count = 0
        self._dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"ParquetStore ready: {self._dir.resolve()}")

    def add(self, record: dict, alerts: list[str], icu_pred, icu_prob):
        row = {col: None for col in PARQUET_SCHEMA}
        for col in PARQUET_SCHEMA:
            row[col] = record.get(col)

        # Overwrite computed fields
        row["icu_pred"]    = icu_pred
        row["icu_prob"]    = icu_prob
        row["icu_actual"]  = record.get("icu_admission")
        row["alert_types"] = ",".join(alerts) if alerts else ""
        row["processed_at"] = datetime.now(timezone.utc).isoformat()

        self._buffer.append(row)
        if len(self._buffer) >= self._flush_every:
            self.flush()

    def flush(self):
        if not self._buffer:
            return

        date_str    = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        date_dir    = self._dir / f"date={date_str}"
        date_dir.mkdir(parents=True, exist_ok=True)

        self._batch_count += 1
        file_path = date_dir / f"batch_{self._batch_count:06d}.parquet"

        df = pd.DataFrame(self._buffer, columns=PARQUET_SCHEMA)

        # Ép kiểu số
        for col in ("age", "bmi", "heart_rate", "respiratory_rate", "spo2",
                    "temperature", "systolic_bp", "wbc", "hemoglobin",
                    "creatinine", "lactate", "platelets", "icu_prob"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ("icu_pred", "icu_actual"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

        df.to_parquet(file_path, index=False, compression="snappy")
        logger.info(
            f"[PARQUET] flushed {len(self._buffer)} records → {file_path.name} "
            f"({file_path.stat().st_size / 1024:.1f} KB)"
        )
        self._buffer.clear()

    def total_batches(self) -> int:
        return self._batch_count


# ══════════════════════════════════════════════════════════════════════════════
# PostgreSQL Store  (Offline)
# ══════════════════════════════════════════════════════════════════════════════

PG_FLUSH = 500   # rows per batch insert

PG_DSN_DEFAULT = "postgresql://admin:admin123@localhost:5432/patients_offline"

PG_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS stream_features (
    subject_id       TEXT,
    gender           TEXT,
    age              DOUBLE PRECISION,
    bmi              DOUBLE PRECISION,
    heart_rate       DOUBLE PRECISION,
    respiratory_rate DOUBLE PRECISION,
    spo2             DOUBLE PRECISION,
    temperature      DOUBLE PRECISION,
    systolic_bp      DOUBLE PRECISION,
    wbc              DOUBLE PRECISION,
    hemoglobin       DOUBLE PRECISION,
    creatinine       DOUBLE PRECISION,
    lactate          DOUBLE PRECISION,
    platelets        DOUBLE PRECISION,
    icu_pred         INTEGER,
    icu_prob         DOUBLE PRECISION,
    icu_actual       INTEGER,
    alert_types      TEXT,
    processed_at     TIMESTAMPTZ
);
"""

PG_COLUMNS = [
    "subject_id", "gender", "age", "bmi",
    "heart_rate", "respiratory_rate", "spo2", "temperature", "systolic_bp",
    "wbc", "hemoglobin", "creatinine", "lactate", "platelets",
    "icu_pred", "icu_prob", "icu_actual",
    "alert_types", "processed_at",
]


class PostgreSQLStore:
    """
    Offline Feature Store — insert batch records vào PostgreSQL.
    Table: stream_features (tự tạo nếu chưa có).

    Cách dùng:
        pg = PostgreSQLStore()
        pg.add(record, alerts, icu_pred, icu_prob)
        pg.flush()   # gọi khi shutdown
    """

    def __init__(self, dsn: str = PG_DSN_DEFAULT, flush_every: int = PG_FLUSH):
        import psycopg2
        self._dsn         = dsn
        self._flush_every = flush_every
        self._buffer: list[tuple] = []
        self._batch_count = 0
        self._conn        = psycopg2.connect(dsn)
        self._conn.autocommit = False
        with self._conn.cursor() as cur:
            cur.execute(PG_CREATE_TABLE)
        self._conn.commit()
        logger.info(f"PostgreSQLStore connected: {dsn}")

    def add(self, record: dict, alerts: list[str], icu_pred, icu_prob):
        def _f(v):
            try:    return float(v)
            except: return None
        def _i(v):
            try:    return int(v)
            except: return None

        row = (
            str(record.get("subject_id", "")),
            str(record.get("gender", "")),
            _f(record.get("age")),
            _f(record.get("bmi")),
            _f(record.get("heart_rate")),
            _f(record.get("respiratory_rate")),
            _f(record.get("spo2")),
            _f(record.get("temperature")),
            _f(record.get("systolic_bp")),
            _f(record.get("wbc")),
            _f(record.get("hemoglobin")),
            _f(record.get("creatinine")),
            _f(record.get("lactate")),
            _f(record.get("platelets")),
            _i(icu_pred),
            _f(icu_prob),
            _i(record.get("icu_admission")),
            ",".join(alerts) if alerts else "",
            datetime.now(timezone.utc).isoformat(),
        )
        self._buffer.append(row)
        if len(self._buffer) >= self._flush_every:
            self.flush()

    def flush(self):
        if not self._buffer:
            return
        self._batch_count += 1
        rows = list(self._buffer)
        self._buffer.clear()
        placeholders = ",".join(["%s"] * len(PG_COLUMNS))
        cols = ",".join(PG_COLUMNS)
        sql = f"INSERT INTO stream_features ({cols}) VALUES ({placeholders})"
        try:
            with self._conn.cursor() as cur:
                cur.executemany(sql, rows)
            self._conn.commit()
            logger.info(f"[POSTGRES] Inserted {len(rows)} rows (batch {self._batch_count})")
        except Exception as e:
            self._conn.rollback()
            logger.error(f"[POSTGRES] Insert failed: {e}")

    def close(self):
        self.flush()
        self._conn.close()

    def total_batches(self) -> int:
        return self._batch_count
