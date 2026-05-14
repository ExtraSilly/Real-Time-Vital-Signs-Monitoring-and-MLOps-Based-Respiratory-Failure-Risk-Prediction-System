"""
Model Serving API — FastAPI

Endpoints:
  GET  /health                   — health check (model + Redis)
  POST /predict                  — predict từ raw features JSON
  GET  /predict/{subject_id}     — lookup Redis Online Store → predict
  GET  /top-risk?n=10            — top N bệnh nhân nguy hiểm (từ Redis ZSET)
  GET  /patient/{subject_id}     — xem full features của patient trong Redis
  GET  /alerts?n=20              — alert log gần nhất
  GET  /stats                    — session counters
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app, CollectorRegistry
from pydantic import BaseModel, Field

from storage_layer import RedisStore

# ── Prometheus Metrics ────────────────────────────────────────────────────────
_REGISTRY = CollectorRegistry(auto_describe=True)

PRED_COUNTER = Counter(
    "icu_predictions_total",
    "Total predictions made",
    ["risk_level", "source"],
    registry=_REGISTRY,
)
PRED_LATENCY = Histogram(
    "icu_prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1.0],
    registry=_REGISTRY,
)
ICU_PROB_HIST = Histogram(
    "icu_probability",
    "Distribution of ICU admission probability scores",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    registry=_REGISTRY,
)
DRIFT_SCORE = Gauge(
    "feature_drift_score",
    "Evidently drift score per feature",
    ["feature"],
    registry=_REGISTRY,
)
DRIFT_DETECTED = Gauge(
    "drift_detected",
    "1 nếu phát hiện data drift trong batch gần nhất",
    registry=_REGISTRY,
)
STREAM_PROCESSED = Gauge(
    "stream_records_processed_total",
    "Total records processed by stream processor (từ Redis)",
    registry=_REGISTRY,
)
STREAM_ALERTS = Gauge(
    "stream_alerts_total",
    "Total alerts fired (từ Redis)",
    registry=_REGISTRY,
)
STREAM_ICU_RISK = Gauge(
    "stream_icu_risk_total",
    "Total ICU risk predictions (từ Redis)",
    registry=_REGISTRY,
)

# ── Config ────────────────────────────────────────────────────────────────────
MLFLOW_URI   = "http://localhost:5000"
MODEL_NAME   = "icu-admission-rf"
MODEL_STAGE  = "latest"

FEATURES = [
    "age", "bmi", "heart_rate", "respiratory_rate", "spo2",
    "temperature", "systolic_bp", "wbc", "hemoglobin",
    "creatinine", "lactate", "platelets", "gender_enc",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── State (shared across requests) ────────────────────────────────────────────
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    mlflow.set_tracking_uri(MLFLOW_URI)
    try:
        _state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{MODEL_STAGE}")
        logger.info(f"Model loaded: {MODEL_NAME} [{MODEL_STAGE}]")
    except Exception as e:
        logger.warning(f"MLflow model load failed: {e}")
        _state["model"] = None

    try:
        _state["redis"] = RedisStore()
    except Exception as e:
        logger.warning(f"Redis unavailable: {e}")
        _state["redis"] = None

    try:
        from monitoring import DriftMonitor
        _state["drift_monitor"] = DriftMonitor()
        logger.info("DriftMonitor ready")
    except Exception as e:
        logger.warning(f"DriftMonitor unavailable: {e}")
        _state["drift_monitor"] = None

    yield

    # Shutdown — nothing to clean up
    _state.clear()


app = FastAPI(
    title="ICU Admission Model Serving API",
    version="1.0.0",
    lifespan=lifespan,
)

# Mount /metrics cho Prometheus scrape
app.mount("/metrics", make_asgi_app(registry=_REGISTRY))


# ── Schemas ───────────────────────────────────────────────────────────────────

class FeaturesIn(BaseModel):
    subject_id:       Optional[str]   = None
    age:              float           = Field(..., ge=0, le=120)
    bmi:              float           = Field(..., ge=5,  le=80)
    heart_rate:       float           = Field(..., ge=0)
    respiratory_rate: float           = Field(..., ge=0)
    spo2:             float           = Field(..., ge=0, le=100)
    temperature:      float           = Field(..., ge=30, le=45)
    systolic_bp:      float           = Field(..., ge=0)
    wbc:              float           = Field(..., ge=0)
    hemoglobin:       float           = Field(..., ge=0)
    creatinine:       float           = Field(..., ge=0)
    lactate:          float           = Field(..., ge=0)
    platelets:        float           = Field(..., ge=0)
    gender:           Optional[str]   = "M"   # M / F → gender_enc 1 / 0

    def to_feature_dict(self) -> dict:
        return {
            "age":               self.age,
            "bmi":               self.bmi,
            "heart_rate":        self.heart_rate,
            "respiratory_rate":  self.respiratory_rate,
            "spo2":              self.spo2,
            "temperature":       self.temperature,
            "systolic_bp":       self.systolic_bp,
            "wbc":               self.wbc,
            "hemoglobin":        self.hemoglobin,
            "creatinine":        self.creatinine,
            "lactate":           self.lactate,
            "platelets":         self.platelets,
            "gender_enc":        1 if str(self.gender).upper() == "M" else 0,
        }


class PredictionOut(BaseModel):
    subject_id:   Optional[str]
    icu_pred:     int
    icu_prob:     float
    risk_level:   str
    source:       str
    vitals:       Optional[dict] = None
    interpretation: Optional[str] = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _predict(features: dict) -> tuple[int, float]:
    model = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    row = pd.DataFrame([[features[f] for f in FEATURES]], columns=FEATURES)
    pred  = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0][1])
    return pred, proba


def _risk_level(prob: float) -> str:
    if prob >= 0.7:  return "HIGH"
    if prob >= 0.4:  return "MEDIUM"
    return "LOW"


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["system"])
def health():
    model_ok = _state.get("model") is not None
    redis_ok = False
    if _state.get("redis"):
        try:
            _state["redis"]._r.ping()
            redis_ok = True
        except Exception:
            pass
    return {
        "status": "ok" if (model_ok and redis_ok) else "degraded",
        "model":  "loaded" if model_ok else "unavailable",
        "redis":  "connected" if redis_ok else "unavailable",
    }


@app.post("/predict", response_model=PredictionOut, tags=["inference"])
def predict(body: FeaturesIn):
    """Predict từ raw features gửi lên trong request body."""
    features = body.to_feature_dict()
    t0 = time.perf_counter()
    icu_pred, icu_prob = _predict(features)
    PRED_LATENCY.observe(time.perf_counter() - t0)
    level = _risk_level(icu_prob)
    PRED_COUNTER.labels(risk_level=level, source="payload").inc()
    ICU_PROB_HIST.observe(icu_prob)
    return PredictionOut(
        subject_id=body.subject_id,
        icu_pred=icu_pred,
        icu_prob=round(icu_prob, 4),
        risk_level=level,
        source="payload",
    )


@app.get("/predict/{subject_id}", response_model=PredictionOut, tags=["inference"])
def predict_from_store(subject_id: str):
    """
    Lookup features từ Redis Online Feature Store rồi predict.
    Không cần gửi features — dùng giá trị đã được stream processor ghi vào Redis.
    """
    redis: RedisStore = _state.get("redis")
    if redis is None:
        raise HTTPException(status_code=503, detail="Redis unavailable")

    features = redis.get_features(subject_id)
    if not features:
        raise HTTPException(
            status_code=404,
            detail=f"Patient '{subject_id}' not found in Online Feature Store (TTL có thể đã hết hoặc chưa được stream)"
        )

    ml_features = {f: (features.get(f) or 0.0) for f in FEATURES}
    t0 = time.perf_counter()
    icu_pred, icu_prob = _predict(ml_features)
    PRED_LATENCY.observe(time.perf_counter() - t0)
    level = _risk_level(icu_prob)
    PRED_COUNTER.labels(risk_level=level, source="redis_online_store").inc()
    ICU_PROB_HIST.observe(icu_prob)

    vitals = {
        "age":              features.get("age"),
        "bmi":              features.get("bmi"),
        "heart_rate":       features.get("heart_rate"),
        "respiratory_rate": features.get("respiratory_rate"),
        "spo2":             features.get("spo2"),
        "temperature":      features.get("temperature"),
        "systolic_bp":      features.get("systolic_bp"),
        "wbc":              features.get("wbc"),
        "hemoglobin":       features.get("hemoglobin"),
        "creatinine":       features.get("creatinine"),
        "lactate":          features.get("lactate"),
        "platelets":        features.get("platelets"),
        "gender":           "M" if features.get("gender_enc") == 1 else "F",
        "feature_ver":      features.get("feature_ver"),
        "written_at":       features.get("written_at"),
    }

    flags = []
    if (features.get("spo2") or 100) < 90:       flags.append("SpO2 thấp (<90%)")
    if (features.get("heart_rate") or 0) > 120:   flags.append("Nhịp tim nhanh (>120)")
    if (features.get("heart_rate") or 999) < 40:  flags.append("Nhịp tim chậm (<40)")
    if (features.get("temperature") or 0) > 39:   flags.append("Sốt cao (>39°C)")
    if (features.get("lactate") or 0) > 4:        flags.append("Lactate cao (>4)")
    if (features.get("creatinine") or 0) > 3:     flags.append("Creatinine cao (>3)")
    interpretation = f"ICU prob={icu_prob:.1%} [{level}]"
    if flags:
        interpretation += " | Cảnh báo: " + ", ".join(flags)

    return PredictionOut(
        subject_id=subject_id,
        icu_pred=icu_pred,
        icu_prob=round(icu_prob, 4),
        risk_level=level,
        source="redis_online_store",
        vitals=vitals,
        interpretation=interpretation,
    )


@app.get("/patient/{subject_id}", tags=["feature-store"])
def get_patient_features(subject_id: str):
    """Xem full features của patient trong Redis Online Store."""
    redis: RedisStore = _state.get("redis")
    if redis is None:
        raise HTTPException(status_code=503, detail="Redis unavailable")
    features = redis.get_features(subject_id)
    if not features:
        raise HTTPException(status_code=404, detail=f"Patient '{subject_id}' not found")
    return {"subject_id": subject_id, "features": features}


@app.get("/top-risk", tags=["monitoring"])
def top_risk(n: int = 10):
    """Top N bệnh nhân có ICU probability cao nhất (Redis ZSET)."""
    redis: RedisStore = _state.get("redis")
    if redis is None:
        raise HTTPException(status_code=503, detail="Redis unavailable")
    results = redis.get_top_risk(n)
    return {
        "top_risk": [
            {"subject_id": sid, "icu_prob": round(score, 4), "risk_level": _risk_level(score)}
            for sid, score in results
        ]
    }


@app.get("/alerts", tags=["monitoring"])
def recent_alerts(n: int = 20):
    """Alert log gần nhất từ Redis."""
    redis: RedisStore = _state.get("redis")
    if redis is None:
        raise HTTPException(status_code=503, detail="Redis unavailable")
    return {"alerts": redis.get_recent_alerts(n)}


@app.get("/stats", tags=["monitoring"])
def stats():
    """Session counters từ Redis — cũng sync vào Prometheus Gauges."""
    redis: RedisStore = _state.get("redis")
    if redis is None:
        raise HTTPException(status_code=503, detail="Redis unavailable")
    raw = redis.get_stats()
    # Sync sang Prometheus
    try:
        STREAM_PROCESSED.set(float(raw.get("total_processed", 0)))
        STREAM_ALERTS.set(float(raw.get("total_alerts", 0)))
        STREAM_ICU_RISK.set(float(raw.get("total_icu_risk", 0)))
    except Exception:
        pass
    return {"stats": raw}


@app.get("/drift", tags=["monitoring"])
def drift_report():
    """
    Chạy Evidently drift detection: so sánh dữ liệu stream gần nhất với
    training data (reference). Kết quả drift score được ghi vào Prometheus Gauges.
    """
    from monitoring import DriftMonitor
    monitor: DriftMonitor = _state.get("drift_monitor")
    if monitor is None:
        raise HTTPException(status_code=503, detail="DriftMonitor chưa được khởi tạo")
    result = monitor.run_report()
    if result is None:
        return {"message": "Chưa đủ dữ liệu để tính drift (cần ít nhất 50 records)"}
    # Ghi drift scores vào Prometheus
    for feat, score in result["feature_scores"].items():
        DRIFT_SCORE.labels(feature=feat).set(score)
    DRIFT_DETECTED.set(1 if result["drift_detected"] else 0)
    return result


@app.get("/dashboard", tags=["system"], response_class=HTMLResponse)
def dashboard():
    """Web dashboard — không cần Streamlit, mở trực tiếp trên trình duyệt."""
    from fastapi.responses import HTMLResponse
    html = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ICU Monitoring Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; background:#0e1117; color:#fff; margin:0; padding:20px; }
    h1   { color:#4fc3f7; border-bottom:2px solid #333; padding-bottom:10px; }
    h2   { color:#81d4fa; margin-top:30px; }
    .grid      { display:grid; grid-template-columns:repeat(3,1fr); gap:15px; margin:15px 0; }
    .grid-2    { display:grid; grid-template-columns:1fr 1fr; gap:20px; margin:15px 0; }
    .card      { background:#1e2130; border-radius:10px; padding:20px; text-align:center; }
    .card .val { font-size:2.2em; font-weight:bold; color:#4fc3f7; }
    .card .lbl { font-size:0.9em; color:#aaa; margin-top:5px; }
    table  { width:100%; border-collapse:collapse; background:#1e2130; border-radius:8px; overflow:hidden; }
    th     { background:#263045; padding:10px; text-align:left; color:#81d4fa; }
    td     { padding:9px 10px; border-bottom:1px solid #2a2a3a; }
    tr:hover td { background:#263045; }
    .HIGH   { background:#ff4b4b; color:#fff; padding:3px 8px; border-radius:4px; font-size:0.85em; }
    .MEDIUM { background:#ffa500; color:#fff; padding:3px 8px; border-radius:4px; font-size:0.85em; }
    .LOW    { background:#21c354; color:#fff; padding:3px 8px; border-radius:4px; font-size:0.85em; }
    .status-ok  { color:#21c354; font-weight:bold; }
    .status-err { color:#ff4b4b; font-weight:bold; }
    .footer { color:#555; font-size:0.8em; margin-top:20px; text-align:right; }
    .lookup { background:#1e2130; border-radius:10px; padding:20px; }
    input  { background:#263045; color:#fff; border:1px solid #444; border-radius:6px; padding:8px 12px; font-size:1em; width:200px; }
    button { background:#4fc3f7; color:#000; border:none; border-radius:6px; padding:9px 18px; font-size:1em; cursor:pointer; margin-left:10px; }
    button:hover { background:#81d4fa; }
    #pred-result { margin-top:15px; }
    .pred-card { display:inline-block; background:#263045; border-radius:8px; padding:15px 25px; margin:5px; text-align:center; }
    .pred-card .pval { font-size:1.6em; font-weight:bold; color:#4fc3f7; }
    .pred-card .plbl { font-size:0.85em; color:#aaa; }
  </style>
</head>
<body>
  <h1>🏥 ICU Admission Monitoring Dashboard</h1>

  <div id="health-row" class="grid"></div>
  <h2>Thống Kê</h2>
  <div id="stats-row" class="grid"></div>

  <div class="grid-2">
    <div>
      <h2>Top 10 Bệnh Nhân Nguy Hiểm</h2>
      <table><thead><tr><th>Subject ID</th><th>ICU Prob</th><th>Risk</th></tr></thead>
      <tbody id="top-risk-body"></tbody></table>
    </div>
    <div>
      <h2>Cảnh Báo Gần Nhất</h2>
      <table><thead><tr><th>Patient</th><th>Alert</th><th>Value</th><th>Time</th></tr></thead>
      <tbody id="alert-body"></tbody></table>
    </div>
  </div>

  <h2>Tra Cứu Bệnh Nhân</h2>
  <div class="lookup">
    <input id="sid-input" type="text" value="197" placeholder="Subject ID">
    <button onclick="predictPatient()">Predict</button>
    <div id="pred-result"></div>
  </div>

  <div class="footer" id="footer"></div>

<script>
const API = "";

async function get(path) {
  try {
    const r = await fetch(API + path);
    const json = await r.json();
    return r.ok ? json : { _err: json.detail || `HTTP ${r.status}` };
  } catch(e) { return null; }
}

function badge(risk) {
  return `<span class="${risk}">${risk}</span>`;
}

async function refresh() {
  // Health
  const h = await get("/health");
  document.getElementById("health-row").innerHTML = h ? `
    <div class="card"><div class="val ${h.status==="ok"?"status-ok":"status-err"}">${h.status.toUpperCase()}</div><div class="lbl">API Status</div></div>
    <div class="card"><div class="val">${h.model}</div><div class="lbl">Model</div></div>
    <div class="card"><div class="val">${h.redis}</div><div class="lbl">Redis</div></div>
  ` : `<div class="card"><div class="val status-err">OFFLINE</div><div class="lbl">API unreachable</div></div>`;

  // Stats
  const s = await get("/stats");
  const st = s?.stats || {};
  document.getElementById("stats-row").innerHTML = `
    <div class="card"><div class="val">${st.total_processed||0}</div><div class="lbl">Records Processed</div></div>
    <div class="card"><div class="val">${st.total_alerts||0}</div><div class="lbl">Alerts Fired</div></div>
    <div class="card"><div class="val">${st.total_icu_risk||0}</div><div class="lbl">ICU Risk Patients</div></div>
  `;

  // Top risk
  const t = await get("/top-risk?n=10");
  document.getElementById("top-risk-body").innerHTML = (t?.top_risk||[])
    .map(p=>`<tr><td>${p.subject_id}</td><td>${(p.icu_prob*100).toFixed(1)}%</td><td>${badge(p.risk_level)}</td></tr>`)
    .join("") || "<tr><td colspan=3 style='color:#555'>Chưa có dữ liệu</td></tr>";

  // Alerts
  const a = await get("/alerts?n=15");
  document.getElementById("alert-body").innerHTML = (a?.alerts||[])
    .map(x=>`<tr><td>${x.subject_id}</td><td>${x.alert_type}</td><td>${Number(x.value).toFixed(1)}</td><td>${x.fired_at.slice(11,19)}</td></tr>`)
    .join("") || "<tr><td colspan=4 style='color:#555'>Không có alert</td></tr>";

  document.getElementById("footer").textContent = "Last refresh: " + new Date().toLocaleTimeString();
}

async function predictPatient() {
  const sid = document.getElementById("sid-input").value.trim();
  const r = await get(`/predict/${sid}`);
  const el = document.getElementById("pred-result");
  if (!r)      { el.innerHTML = "<span style='color:#ff4b4b'>Không thể kết nối API</span>"; return; }
  if (r._err)  { el.innerHTML = `<span style='color:#ff4b4b'>${r._err}</span>`; return; }
  el.innerHTML = `
    <div class="pred-card"><div class="pval">${r.icu_pred===1?"Có nguy cơ":"An toàn"}</div><div class="plbl">ICU Prediction</div></div>
    <div class="pred-card"><div class="pval">${(r.icu_prob*100).toFixed(1)}%</div><div class="plbl">ICU Probability</div></div>
    <div class="pred-card"><div class="pval">${badge(r.risk_level)}</div><div class="plbl">Risk Level</div></div>
  `;
}

refresh();
setInterval(refresh, 10000);
</script>
</body>
</html>"""
    return HTMLResponse(content=html)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("serve_api:app", host="0.0.0.0", port=8000, reload=False)
