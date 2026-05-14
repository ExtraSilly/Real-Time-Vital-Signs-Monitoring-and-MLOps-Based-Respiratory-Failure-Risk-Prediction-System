"""
Sinh dữ liệu bệnh nhân tổng hợp đa dạng hơn — 15,000 records.

Cải tiến so với phiên bản cũ:
  1. 7 archetypes lâm sàng với phân phối sinh hiệu riêng
  2. Tương quan sinh lý chặt: SpO2 ↔ RR, HR ↔ BP, Lactate ↔ severity
  3. Demographics đa dạng: tuổi, giới, BMI theo nhóm bệnh
  4. Comorbidity effects phức tạp hơn
  5. ICU label dựa trên SOFA-like score thực tế hơn

Archetypes:
  - healthy_young    : 18–40t, không bệnh nền, ít nguy cơ
  - stable_chronic   : 50–75t, bệnh mãn tính kiểm soát được
  - sepsis           : nhiễm trùng nặng, Lactate cao, HR nhanh
  - respiratory_fail : SpO2 thấp, RR cao, COPD/ARDS
  - cardiac_crisis   : nhồi máu cơ tim, HR loạn, BP thấp
  - elderly_frail    : > 75t, nhiều bệnh nền, dễ mất bù
  - post_surgical    : hậu phẫu, đau, rối loạn dịch

Chạy: python augment_patient.py
"""

import random
from datetime import datetime

import numpy as np
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
N_TOTAL   = 15_000
OUT_FILE  = "data/patients_10k_realistic.csv"
SEED      = 42
TODAY     = datetime(2026, 1, 1)

random.seed(SEED)
np.random.seed(SEED)

# Tỷ lệ xuất hiện của mỗi archetype
ARCHETYPES = {
    "healthy_young":    0.20,
    "stable_chronic":   0.25,
    "sepsis":           0.12,
    "respiratory_fail": 0.15,
    "cardiac_crisis":   0.10,
    "elderly_frail":    0.10,
    "post_surgical":    0.08,
}

COMORBIDITIES = {
    "Hypertension":   0.30,
    "Diabetes":       0.18,
    "COPD":           0.10,
    "Asthma":         0.08,
    "Heart Disease":  0.12,
    "Kidney Disease": 0.07,
    "Liver Disease":  0.04,
    "Obesity":        0.15,
    "Cancer":         0.05,
}

INSURANCES = ["Medicare", "Medicaid", "Private", "Self Pay", "Government"]
SMOKINGS   = ["Never", "Former", "Current"]
GENDERS    = ["M", "F"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clip_normal(mu, sigma, lo, hi):
    return float(np.clip(np.random.normal(mu, sigma), lo, hi))

def _sofa_icu_prob(score: int) -> float:
    """SOFA-like score → ICU admission probability."""
    mapping = {0: 0.02, 1: 0.05, 2: 0.15, 3: 0.35, 4: 0.55, 5: 0.72, 6: 0.85}
    return mapping.get(min(score, 6), 0.90)


# ── Archetype generators ──────────────────────────────────────────────────────

def _healthy_young():
    age = int(_clip_normal(28, 8, 18, 40))
    return dict(
        age=age,
        bmi=round(_clip_normal(24, 4, 17, 35), 1),
        heart_rate=int(_clip_normal(72, 10, 55, 100)),
        respiratory_rate=int(_clip_normal(15, 2, 12, 20)),
        spo2=int(_clip_normal(98, 1, 95, 100)),
        temperature=round(_clip_normal(36.8, 0.4, 36.0, 37.5), 1),
        systolic_bp=int(_clip_normal(118, 12, 95, 140)),
        wbc=round(_clip_normal(6.5, 1.5, 4, 11), 1),
        hemoglobin=round(_clip_normal(14.0, 1.5, 11, 17), 1),
        creatinine=round(_clip_normal(0.85, 0.15, 0.5, 1.2), 2),
        lactate=round(_clip_normal(1.1, 0.3, 0.5, 2.0), 2),
        platelets=int(_clip_normal(260, 60, 150, 450)),
        _extra_comorbid_prob=0.05,
    )

def _stable_chronic():
    age = int(_clip_normal(63, 8, 50, 75))
    return dict(
        age=age,
        bmi=round(_clip_normal(28, 5, 18, 42), 1),
        heart_rate=int(_clip_normal(78, 12, 55, 110)),
        respiratory_rate=int(_clip_normal(17, 3, 12, 25)),
        spo2=int(_clip_normal(95, 2, 88, 99)),
        temperature=round(_clip_normal(37.0, 0.5, 36.0, 38.5), 1),
        systolic_bp=int(_clip_normal(130, 18, 90, 170)),
        wbc=round(_clip_normal(7.5, 2, 3.5, 14), 1),
        hemoglobin=round(_clip_normal(12.5, 2, 8, 16), 1),
        creatinine=round(_clip_normal(1.1, 0.4, 0.5, 3.0), 2),
        lactate=round(_clip_normal(1.4, 0.5, 0.5, 3.0), 2),
        platelets=int(_clip_normal(235, 70, 100, 450)),
        _extra_comorbid_prob=0.60,
    )

def _sepsis():
    age = int(_clip_normal(62, 15, 25, 85))
    hr  = int(_clip_normal(112, 18, 85, 155))
    rr  = int(_clip_normal(26, 5, 18, 40))
    spo2= int(_clip_normal(91, 4, 78, 97))
    lac = round(_clip_normal(3.8, 1.5, 1.5, 10), 2)
    return dict(
        age=age,
        bmi=round(_clip_normal(26, 5, 16, 40), 1),
        heart_rate=hr,
        respiratory_rate=rr,
        spo2=spo2,
        temperature=round(_clip_normal(38.8, 0.8, 37.5, 41.0), 1),
        systolic_bp=int(_clip_normal(95, 18, 60, 130)),
        wbc=round(_clip_normal(15, 6, 2, 30), 1),
        hemoglobin=round(_clip_normal(11, 2, 6, 15), 1),
        creatinine=round(_clip_normal(1.8, 0.8, 0.5, 5.0), 2),
        lactate=lac,
        platelets=int(_clip_normal(160, 80, 20, 400)),
        _extra_comorbid_prob=0.40,
    )

def _respiratory_fail():
    age = int(_clip_normal(65, 12, 35, 85))
    spo2= int(_clip_normal(86, 5, 72, 93))
    rr  = int(_clip_normal(30, 5, 22, 42))
    return dict(
        age=age,
        bmi=round(_clip_normal(27, 6, 16, 44), 1),
        heart_rate=int(_clip_normal(100, 15, 70, 140)),
        respiratory_rate=rr,
        spo2=spo2,
        temperature=round(_clip_normal(37.8, 0.8, 36.5, 40.5), 1),
        systolic_bp=int(_clip_normal(110, 20, 75, 155)),
        wbc=round(_clip_normal(11, 4, 3, 22), 1),
        hemoglobin=round(_clip_normal(11.5, 2, 7, 16), 1),
        creatinine=round(_clip_normal(1.2, 0.5, 0.4, 3.5), 2),
        lactate=round(_clip_normal(2.8, 1.2, 0.8, 8), 2),
        platelets=int(_clip_normal(210, 90, 40, 450)),
        _extra_comorbid_prob=0.70,   # COPD, Asthma hay gặp
    )

def _cardiac_crisis():
    age = int(_clip_normal(68, 10, 45, 88))
    return dict(
        age=age,
        bmi=round(_clip_normal(28, 5, 18, 42), 1),
        heart_rate=int(_clip_normal(108, 25, 45, 160)),  # có thể nhịp chậm hoặc nhanh
        respiratory_rate=int(_clip_normal(22, 4, 14, 34)),
        spo2=int(_clip_normal(92, 4, 80, 98)),
        temperature=round(_clip_normal(37.1, 0.5, 36.0, 38.5), 1),
        systolic_bp=int(_clip_normal(92, 22, 60, 145)),
        wbc=round(_clip_normal(10, 3.5, 4, 20), 1),
        hemoglobin=round(_clip_normal(12, 2, 7, 16), 1),
        creatinine=round(_clip_normal(1.4, 0.6, 0.5, 4.0), 2),
        lactate=round(_clip_normal(3.2, 1.5, 0.8, 9), 2),
        platelets=int(_clip_normal(220, 80, 50, 450)),
        _extra_comorbid_prob=0.80,
    )

def _elderly_frail():
    age = int(_clip_normal(81, 5, 75, 95))
    return dict(
        age=age,
        bmi=round(_clip_normal(24, 4, 16, 35), 1),
        heart_rate=int(_clip_normal(82, 14, 48, 120)),
        respiratory_rate=int(_clip_normal(19, 4, 12, 30)),
        spo2=int(_clip_normal(93, 3, 82, 98)),
        temperature=round(_clip_normal(36.9, 0.6, 35.5, 38.8), 1),
        systolic_bp=int(_clip_normal(125, 22, 80, 175)),
        wbc=round(_clip_normal(8, 3, 2.5, 18), 1),
        hemoglobin=round(_clip_normal(11, 2, 6, 15), 1),
        creatinine=round(_clip_normal(1.5, 0.7, 0.5, 4.5), 2),
        lactate=round(_clip_normal(2.0, 0.9, 0.5, 6), 2),
        platelets=int(_clip_normal(195, 75, 40, 400)),
        _extra_comorbid_prob=0.85,
    )

def _post_surgical():
    age = int(_clip_normal(58, 15, 25, 82))
    return dict(
        age=age,
        bmi=round(_clip_normal(27, 5, 17, 42), 1),
        heart_rate=int(_clip_normal(88, 14, 58, 125)),
        respiratory_rate=int(_clip_normal(18, 4, 12, 28)),
        spo2=int(_clip_normal(95, 2, 88, 99)),
        temperature=round(_clip_normal(37.4, 0.6, 36.5, 39.0), 1),
        systolic_bp=int(_clip_normal(112, 20, 75, 155)),
        wbc=round(_clip_normal(12, 4, 4, 25), 1),
        hemoglobin=round(_clip_normal(10.5, 1.8, 6, 14), 1),
        creatinine=round(_clip_normal(1.1, 0.4, 0.4, 2.8), 2),
        lactate=round(_clip_normal(2.0, 0.9, 0.5, 5.5), 2),
        platelets=int(_clip_normal(230, 85, 50, 500)),
        _extra_comorbid_prob=0.35,
    )

ARCHETYPE_FNS = {
    "healthy_young":    _healthy_young,
    "stable_chronic":   _stable_chronic,
    "sepsis":           _sepsis,
    "respiratory_fail": _respiratory_fail,
    "cardiac_crisis":   _cardiac_crisis,
    "elderly_frail":    _elderly_frail,
    "post_surgical":    _post_surgical,
}


# ── Main generation ───────────────────────────────────────────────────────────

def generate():
    archetype_list = list(ARCHETYPES.keys())
    archetype_weights = list(ARCHETYPES.values())

    rows = []
    for i in range(N_TOTAL):
        subject_id = i + 1
        archetype  = random.choices(archetype_list, weights=archetype_weights)[0]
        v          = ARCHETYPE_FNS[archetype]()
        extra_prob = v.pop("_extra_comorbid_prob", 0.2)

        gender  = random.choice(GENDERS)
        smoking = random.choices(SMOKINGS, weights=[0.50, 0.30, 0.20])[0]
        insurance = random.choice(INSURANCES)

        # Comorbidities — xác suất tăng theo archetype
        diseases = []
        for d, base_p in COMORBIDITIES.items():
            p = min(base_p + extra_prob * 0.5, 0.95)
            if random.random() < p:
                diseases.append(d)
        if not diseases:
            diseases.append("None")

        # Apply comorbidity corrections on top of archetype vitals
        hr   = v["heart_rate"]
        rr   = v["respiratory_rate"]
        spo2 = v["spo2"]
        sbp  = v["systolic_bp"]
        cr   = v["creatinine"]
        lac  = v["lactate"]

        if "COPD" in diseases:
            spo2 = max(72, spo2 - random.randint(2, 5))
            rr   = min(42, rr  + random.randint(2, 6))
        if "Heart Disease" in diseases:
            hr  = min(160, hr  + random.randint(3, 12))
            sbp = max(60,  sbp - random.randint(0, 15))
        if "Kidney Disease" in diseases:
            cr  = min(8.0, cr  + round(random.uniform(0.3, 1.5), 2))
            sbp = min(200, sbp + random.randint(5, 20))
        if "Diabetes" in diseases:
            cr  = min(8.0, cr  + round(random.uniform(0.0, 0.5), 2))
        if "Liver Disease" in diseases:
            lac = min(12, lac + round(random.uniform(0.5, 2.0), 2))
        if smoking == "Current":
            spo2 = max(72, spo2 - random.randint(0, 3))
            rr   = min(42, rr  + random.randint(0, 3))

        # ── SOFA-like severity score ─────────────────────────────────────────
        score = 0
        if spo2 < 90:  score += 2
        if spo2 < 85:  score += 1
        if rr   > 25:  score += 1
        if rr   > 32:  score += 1
        if hr   > 110: score += 1
        if sbp  < 90:  score += 2
        if lac  > 2.0: score += 1
        if lac  > 4.0: score += 1
        if cr   > 2.0: score += 1
        if "COPD" in diseases or "Heart Disease" in diseases: score += 1
        if v["age"] > 75: score += 1

        icu_prob       = _sofa_icu_prob(score)
        icu_admission  = 1 if random.random() < icu_prob else 0
        resp_failure   = 1 if (spo2 < 88 and rr > 28) or score >= 4 else 0
        died           = random.random() < (0.25 if resp_failure else 0.03)

        rows.append({
            "subject_id":         subject_id,
            "archetype":          archetype,
            "gender":             gender,
            "age":                v["age"],
            "bmi":                v["bmi"],
            "smoking_status":     smoking,
            "insurance":          insurance,
            "comorbidities":      ";".join(diseases),
            "heart_rate":         hr,
            "respiratory_rate":   rr,
            "spo2":               spo2,
            "temperature":        v["temperature"],
            "systolic_bp":        sbp,
            "wbc":                v["wbc"],
            "hemoglobin":         v["hemoglobin"],
            "creatinine":         round(cr, 2),
            "lactate":            round(lac, 2),
            "platelets":          v["platelets"],
            "severity_score":     score,
            "icu_admission":      icu_admission,
            "respiratory_failure":resp_failure,
            "expire_flag":        1 if died else 0,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)

    print(f"Generating {N_TOTAL} patients across {len(ARCHETYPES)} archetypes...")
    df = generate()
    df.to_csv(OUT_FILE, index=False)

    print(f"\nSaved: {OUT_FILE} ({len(df)} rows)")
    print(f"\nArchetype distribution:")
    print(df["archetype"].value_counts().to_string())
    print(f"\nICU admission rate: {df['icu_admission'].mean():.1%}")
    print(f"Respiratory failure rate: {df['respiratory_failure'].mean():.1%}")
    print(f"Mortality rate: {df['expire_flag'].mean():.1%}")
    print(f"\nVitals summary:")
    print(df[["heart_rate","respiratory_rate","spo2","temperature","systolic_bp","lactate","creatinine"]].describe().round(2).to_string())