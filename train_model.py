"""
Train RandomForest để dự đoán icu_admission từ patient vitals.
Log experiment + register model lên MLflow.

Chạy: python train_model.py
"""
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    classification_report, confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder

# ── Config ────────────────────────────────────────────────────────────────────
CSV_FILE        = "data/patients_10k_realistic.csv"
MLFLOW_URI      = "http://localhost:5000"
EXPERIMENT_NAME = "icu-admission-prediction"
MODEL_NAME      = "icu-admission-rf"
TARGET          = "icu_admission"

FEATURES = [
    "age", "bmi", "heart_rate", "respiratory_rate",
    "spo2", "temperature", "systolic_bp",
    "wbc", "hemoglobin", "creatinine", "lactate", "platelets",
    "gender_enc",
]

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth":    10,
    "random_state": 42,
    "n_jobs":       -1,
}


# ── Data preparation ──────────────────────────────────────────────────────────

def load_and_prepare(csv_file: str):
    df = pd.read_csv(csv_file)

    # Encode gender M/F → 0/1
    le = LabelEncoder()
    df["gender_enc"] = le.fit_transform(df["gender"].fillna("F"))

    # Cast numerics
    for col in FEATURES + [TARGET]:
        if col != "gender_enc":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=FEATURES + [TARGET])
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# ── Train & log ───────────────────────────────────────────────────────────────

def train():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_and_prepare(CSV_FILE)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    with mlflow.start_run(run_name="rf-baseline"):

        # Log params
        mlflow.log_params(RF_PARAMS)
        mlflow.log_param("features", FEATURES)
        mlflow.log_param("target", TARGET)

        # Train
        model = RandomForestClassifier(**RF_PARAMS)
        model.fit(X_train, y_train)

        # Evaluate
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("roc_auc",  auc)

        print(f"\nAccuracy : {acc:.4f}")
        print(f"ROC-AUC  : {auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Log feature importance
        importances = dict(zip(FEATURES, model.feature_importances_))
        for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
            mlflow.log_metric(f"fi_{feat}", round(imp, 4))
            print(f"  {feat:<25} {imp:.4f}")

        # Register model
        mlflow.sklearn.log_model(
            sk_model        = model,
            artifact_path   = "model",
            registered_model_name = MODEL_NAME,
            input_example   = X_train.iloc[:3],
        )

        print(f"\nModel registered: '{MODEL_NAME}' @ {MLFLOW_URI}")
        print(f"MLflow UI: {MLFLOW_URI}")


if __name__ == "__main__":
    train()
