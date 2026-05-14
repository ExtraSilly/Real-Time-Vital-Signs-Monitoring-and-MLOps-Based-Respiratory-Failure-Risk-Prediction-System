"""
Streamlit Web UI — ICU Admission Monitoring Dashboard
Kết nối trực tiếp tới FastAPI serve_api.py (http://localhost:8000)
"""
import time
import requests
import pandas as pd
import streamlit as st

API         = "http://localhost:8000"
REFRESH_SEC = 10

st.set_page_config(
    page_title="ICU Monitoring Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("ICU Admission Monitoring Dashboard")
st.caption(f"Realtime data từ Redis Online Feature Store — tự động refresh mỗi {REFRESH_SEC} giây")


# ── Helpers ───────────────────────────────────────────────────────────────────

def fetch(path: str):
    try:
        r = requests.get(f"{API}{path}", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None

def color_risk(val):
    colors = {
        "HIGH":   "background-color:#ff4b4b;color:white",
        "MEDIUM": "background-color:#ffa500;color:white",
        "LOW":    "background-color:#21c354;color:white",
    }
    return colors.get(val, "")


# ── Health check ──────────────────────────────────────────────────────────────

health = fetch("/health")
col_h1, col_h2, col_h3 = st.columns(3)
col_h1.metric("API", "Online" if health else "Offline",
              delta="OK" if health else "ERR",
              delta_color="normal" if health else "inverse")
if health:
    col_h2.metric("Model", health.get("model", "?"))
    col_h3.metric("Redis",  health.get("redis",  "?"))

st.divider()

# ── Stats counters ────────────────────────────────────────────────────────────

stats_data = fetch("/stats")
stats = stats_data.get("stats", {}) if stats_data else {}

c1, c2, c3 = st.columns(3)
c1.metric("Records Processed", stats.get("total_processed", 0))
c2.metric("Alerts Fired",      stats.get("total_alerts",    0))
c3.metric("ICU Risk Patients", stats.get("total_icu_risk",  0))

st.divider()

# ── Top Risk + Recent Alerts ──────────────────────────────────────────────────

col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("Top 10 Bệnh Nhân Nguy Hiểm Nhất")
    top = fetch("/top-risk?n=10")
    if top and top.get("top_risk"):
        df_top = pd.DataFrame(top["top_risk"])
        df_top["icu_prob"] = df_top["icu_prob"].apply(lambda x: f"{x:.1%}")
        st.dataframe(
            df_top.style.applymap(color_risk, subset=["risk_level"]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Chưa có dữ liệu. Chạy stream processor trước.")

with col_right:
    st.subheader("Cảnh Báo Gần Nhất")
    alerts_data = fetch("/alerts?n=15")
    if alerts_data and alerts_data.get("alerts"):
        df_alert = pd.DataFrame(alerts_data["alerts"])[
            ["subject_id", "alert_type", "value", "fired_at"]
        ]
        df_alert["fired_at"] = pd.to_datetime(df_alert["fired_at"]).dt.strftime("%H:%M:%S")
        df_alert["value"]    = df_alert["value"].apply(lambda x: f"{x:.1f}")
        st.dataframe(df_alert, use_container_width=True, hide_index=True)
    else:
        st.info("Không có alert nào.")

st.divider()

# ── Patient Lookup ────────────────────────────────────────────────────────────

st.subheader("Tra Cứu Bệnh Nhân")
sid_input = st.text_input("Nhập Subject ID", value="197")
if st.button("Predict"):
    try:
        r      = requests.get(f"{API}/predict/{sid_input}", timeout=5)
        result = r.json()
    except Exception as e:
        st.error(str(e))
        result = None

    if result:
        if "detail" in result:
            st.error(result["detail"])
        else:
            rc1, rc2, rc3 = st.columns(3)
            risk  = result.get("risk_level", "")
            emoji = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟢"}.get(risk, "⚪")
            rc1.metric("ICU Prediction", "Có nguy cơ" if result["icu_pred"] == 1 else "An toàn")
            rc2.metric("ICU Probability", f"{result['icu_prob']:.1%}")
            rc3.metric("Risk Level", f"{emoji} {risk}")

            if result.get("vitals"):
                st.markdown("**Vitals từ Online Feature Store:**")
                v = result["vitals"]
                v1, v2, v3, v4 = st.columns(4)
                v1.metric("Heart Rate",  f"{v.get('heart_rate',  '-')} bpm")
                v2.metric("SpO2",        f"{v.get('spo2',        '-')}%")
                v3.metric("Temperature", f"{v.get('temperature', '-')}°C")
                v4.metric("Sys BP",      f"{v.get('systolic_bp', '-')} mmHg")

                v5, v6, v7, v8 = st.columns(4)
                v5.metric("Age",        v.get("age",        "-"))
                v6.metric("Lactate",    v.get("lactate",    "-"))
                v7.metric("Creatinine", v.get("creatinine", "-"))
                v8.metric("Gender",     v.get("gender",     "-"))

st.divider()
st.caption(f"Last refresh: {time.strftime('%H:%M:%S')}")

# Auto refresh — Streamlit built-in, không cần package ngoài
time.sleep(REFRESH_SEC)
st.rerun()