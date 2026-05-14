"""
Time-Series Feature Engineering — dùng chung cho training và streaming.

Thay vì dùng sequence model (LSTM/Transformer), ta dùng sliding window:
  Với mỗi sinh hiệu, tính các thống kê trên N readings gần nhất:
    delta1  — thay đổi so với lần đo trước (xu hướng tức thì)
    mean    — trung bình window (baseline ổn định)
    min/max — cực trị trong window (bắt spike)
    range   — biên độ dao động (độ bất ổn)

Tổng: 13 base + 25 ts + 4 clinical_flags = 42 features
"""

HISTORY_SIZE = 3   # số readings lưu lại per patient

VITALS = [
    "heart_rate", "respiratory_rate",
    "spo2", "temperature", "systolic_bp",
]
LABS = ["wbc", "hemoglobin", "creatinine", "lactate", "platelets"]
DEMOGRAPHICS = ["age", "bmi", "gender_enc"]

BASE_FEATURES = DEMOGRAPHICS + VITALS + LABS          # 13
TS_STATS      = ["delta1", "mean", "min", "max", "range"]
TS_FEATURES   = [f"{v}_{s}" for v in VITALS for s in TS_STATS]  # 25
CLINICAL_FLAGS = [
    "spo2_below90",      # SpO2 < 90 → suy hô hấp
    "hr_tachycardia",    # HR > 100  → tim bù trừ
    "lactate_high",      # Lac > 2.0 → sốc mô
    "creatinine_high",   # Cr > 1.5  → thận suy
]

ALL_FEATURES = BASE_FEATURES + TS_FEATURES + CLINICAL_FLAGS  # 42


def compute(current: dict, history: list[dict]) -> dict:
    """
    Tính toàn bộ 42 features từ reading hiện tại + lịch sử.

    Args:
        current : dict chứa sinh hiệu bệnh nhân hiện tại
        history : list[dict] sorted oldest→newest, KHÔNG bao gồm current
                  (rỗng nếu bệnh nhân xuất hiện lần đầu)
    Returns:
        dict với đúng 42 keys = ALL_FEATURES
    """
    f = {}

    # ── Demographics + base vitals/labs ──────────────────────────────────────
    gender_enc = 1 if str(current.get("gender", "")).upper() == "M" else 0
    current_with_enc = {**current, "gender_enc": gender_enc}

    for col in BASE_FEATURES:
        f[col] = _f(current_with_enc.get(col, 0))

    # ── Time-series features per vital sign ──────────────────────────────────
    for col in VITALS:
        curr_val = _f(current.get(col, 0))
        prev_vals = [_f(h.get(col, curr_val)) for h in history]

        if prev_vals:
            prev1   = prev_vals[-1]
            all_v   = prev_vals + [curr_val]
            f[f"{col}_delta1"] = curr_val - prev1
            f[f"{col}_mean"]   = sum(all_v) / len(all_v)
            f[f"{col}_min"]    = min(all_v)
            f[f"{col}_max"]    = max(all_v)
            f[f"{col}_range"]  = max(all_v) - min(all_v)
        else:
            # Lần đầu gặp bệnh nhân — delta = 0, window = giá trị hiện tại
            f[f"{col}_delta1"] = 0.0
            f[f"{col}_mean"]   = curr_val
            f[f"{col}_min"]    = curr_val
            f[f"{col}_max"]    = curr_val
            f[f"{col}_range"]  = 0.0

    # ── Clinical severity flags ───────────────────────────────────────────────
    f["spo2_below90"]    = 1.0 if f["spo2"]       < 90  else 0.0
    f["hr_tachycardia"]  = 1.0 if f["heart_rate"]  > 100 else 0.0
    f["lactate_high"]    = 1.0 if f["lactate"]     > 2.0 else 0.0
    f["creatinine_high"] = 1.0 if f["creatinine"]  > 1.5 else 0.0

    return f


def to_dataframe(features: dict) -> "pd.DataFrame":
    """Chuyển feature dict → DataFrame 1 row với đúng thứ tự cột."""
    import pandas as pd
    return pd.DataFrame([[features.get(col, 0.0) for col in ALL_FEATURES]],
                        columns=ALL_FEATURES)


def _f(val) -> float:
    try:    return float(val)
    except: return 0.0