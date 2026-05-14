"""
Train LightGBM với Time-Series Feature Engineering.

Thay thế RandomForest — LightGBM học được:
  - Tổ hợp phi tuyến của 42 features
  - Temporal delta (xu hướng thay đổi sinh hiệu)
  - Clinical severity flags
  - Nhanh hơn RF ~5x trên CPU, thường có AUC tốt hơn

Feature engineering:
  - Sliding window 3 readings per patient (synthetic cho training)
  - 13 base + 25 time-series stats + 4 clinical flags = 42 features

Chạy: python train_model_lgbm.py
"""

import logging

import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import ts_features as tsf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
CSV_FILE        = "data/patients_10k_realistic.csv"
MLFLOW_URI      = "http://localhost:5000"
EXPERIMENT_NAME = "icu-admission-prediction"
MODEL_NAME      = "icu-admission-lgbm"     # tên mới, không ghi đè RF
TARGET          = "icu_admission"

LGBM_PARAMS = {
    "n_estimators":    500,
    "learning_rate":   0.05,
    "max_depth":       7,
    "num_leaves":      63,
    "min_child_samples": 20,
    "subsample":       0.8,
    "colsample_bytree": 0.8,
    "reg_alpha":       0.1,
    "reg_lambda":      0.1,
    "random_state":    42,
    "n_jobs":          -1,
    "verbose":         -1,
}

NOISE_RATIO = 0.08   # ±8% std noise khi sinh synthetic history


# ── Synthetic Time-Series Augmentation ───────────────────────────────────────

def _augment_row(row: pd.Series, stds: dict, n_prev: int = 2) -> dict:
    """
    Với mỗi row (bệnh nhân), tạo n_prev "readings trước đó" bằng cách
    thêm Gaussian noise vào sinh hiệu hiện tại.
    """
    history = []
    for _ in range(n_prev):
        prev = {}
        for col in tsf.VITALS:
            noise = np.random.normal(0, stds.get(col, 0))
            prev[col] = max(0.0, float(row.get(col, 0)) + noise)
        history.append(prev)
    return tsf.compute(row.to_dict(), history)


def build_training_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính 42 time-series features cho toàn bộ CSV.
    Mỗi row sinh 2 "readings lịch sử" giả bằng Gaussian noise.
    """
    # Chuẩn bị noise scale = 8% std của mỗi vital
    stds = {col: df[col].std() * NOISE_RATIO for col in tsf.VITALS if col in df.columns}

    logger.info(f"Building time-series features for {len(df)} rows...")
    rows = [_augment_row(row, stds) for _, row in df.iterrows()]
    feat_df = pd.DataFrame(rows, columns=tsf.ALL_FEATURES)

    logger.info(
        f"Feature matrix: {feat_df.shape} | "
        f"base={len(tsf.BASE_FEATURES)} ts={len(tsf.TS_FEATURES)} "
        f"flags={len(tsf.CLINICAL_FLAGS)}"
    )
    return feat_df


# ── Data Preparation ──────────────────────────────────────────────────────────

def load_data(csv_file: str):
    df = pd.read_csv(csv_file)

    # Encode gender
    le = LabelEncoder()
    df["gender_enc"] = le.fit_transform(df["gender"].fillna("F"))

    # Cast numerics
    for col in tsf.BASE_FEATURES + [TARGET]:
        if col != "gender_enc" and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=tsf.BASE_FEATURES + [TARGET])
    logger.info(f"CSV loaded: {len(df)} rows after dropna")
    return df


# ── Train ─────────────────────────────────────────────────────────────────────

def train():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # 1. Load + feature engineering
    raw_df = load_data(CSV_FILE)
    X_all  = build_training_features(raw_df)
    y_all  = raw_df[TARGET].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 2. Train + log MLflow
    run_name = "lgbm-timeseries"
    with mlflow.start_run(run_name=run_name):

        mlflow.log_params({
            **LGBM_PARAMS,
            "n_features":    len(tsf.ALL_FEATURES),
            "window_size":   tsf.HISTORY_SIZE,
            "noise_ratio":   NOISE_RATIO,
            "features_base": len(tsf.BASE_FEATURES),
            "features_ts":   len(tsf.TS_FEATURES),
            "features_flags":len(tsf.CLINICAL_FLAGS),
        })

        # Train
        model = lgb.LGBMClassifier(**LGBM_PARAMS)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(100)],
        )

        # Evaluate
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        f1  = f1_score(y_test, y_pred)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("roc_auc",  auc)
        mlflow.log_metric("f1_score", f1)

        logger.info(f"\nAccuracy : {acc:.4f}")
        logger.info(f"ROC-AUC  : {auc:.4f}")
        logger.info(f"F1-Score : {f1:.4f}")
        logger.info("\n" + classification_report(y_test, y_pred))

        # Feature importance
        importance = dict(zip(tsf.ALL_FEATURES, model.feature_importances_))
        top10 = sorted(importance.items(), key=lambda x: -x[1])[:10]
        logger.info("\nTop 10 features:")
        for feat, imp in top10:
            mlflow.log_metric(f"fi_{feat}", round(float(imp), 4))
            logger.info(f"  {feat:<30} {imp:.0f}")

        # Register
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            input_example=X_train.iloc[:3],
        )

        logger.info(f"\nModel registered: '{MODEL_NAME}' @ {MLFLOW_URI}")


if __name__ == "__main__":
    train()