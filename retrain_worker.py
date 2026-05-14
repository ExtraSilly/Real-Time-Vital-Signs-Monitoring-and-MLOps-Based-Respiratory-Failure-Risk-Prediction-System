"""
Retrain Worker — Tự động retrain khi phát hiện data drift

Flow:
  1. Poll /drift endpoint mỗi POLL_INTERVAL giây
  2. Nếu drift_detected=True VÀ drift_score > DRIFT_THRESHOLD:
     a. Load dữ liệu mới nhất từ Parquet Offline Store
     b. Merge với training data gốc (nếu Parquet chưa đủ)
     c. Train RandomForestClassifier mới
     d. Evaluate — chỉ register nếu model mới tốt hơn model hiện tại
     e. Register version mới trong MLflow Registry
     f. Log metrics + tag retrain trigger

Chạy: python retrain_worker.py
"""

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ── Config ────────────────────────────────────────────────────────────────────
API_URL          = "http://localhost:8000"
MLFLOW_URI       = "http://localhost:5000"
MODEL_NAME       = "icu-admission-rf"
EXPERIMENT_NAME  = "icu-admission-prediction"

DRIFT_THRESHOLD  = 0.3     # drift_share > 30% → trigger retrain
MIN_IMPROVEMENT  = 0.005   # model mới phải tốt hơn ít nhất 0.5% ROC-AUC
POLL_INTERVAL    = 60      # kiểm tra drift mỗi 60 giây
MIN_PARQUET_ROWS = 200     # cần ít nhất N rows Parquet để retrain có ý nghĩa
FALLBACK_CSV     = "data/patients_10k_realistic.csv"
PARQUET_DIR      = "output/parquet_output"

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth":    10,
    "random_state": 42,
    "n_jobs":       -1,
}

FEATURES = [
    "age", "bmi", "heart_rate", "respiratory_rate", "spo2",
    "temperature", "systolic_bp", "wbc", "hemoglobin",
    "creatinine", "lactate", "platelets", "gender_enc",
]
TARGET = "icu_admission"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def check_drift() -> dict | None:
    """Gọi /drift endpoint, trả về kết quả hoặc None nếu lỗi."""
    try:
        r = requests.get(f"{API_URL}/drift", timeout=15)
        if r.status_code == 200:
            return r.json()
        logger.warning(f"/drift returned {r.status_code}: {r.text[:100]}")
    except Exception as e:
        logger.error(f"Cannot reach /drift: {e}")
    return None


def get_current_model_auc() -> float:
    """Lấy ROC-AUC của model version mới nhất từ MLflow."""
    try:
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_URI)
        versions = client.get_latest_versions(MODEL_NAME)
        if not versions:
            return 0.0
        run_id = versions[0].run_id
        run = client.get_run(run_id)
        return float(run.data.metrics.get("roc_auc", 0.0))
    except Exception as e:
        logger.warning(f"Cannot get current model AUC: {e}")
        return 0.0


def load_parquet_data() -> pd.DataFrame:
    """Đọc tất cả Parquet files từ offline store."""
    parquet_root = Path(PARQUET_DIR)
    if not parquet_root.exists():
        return pd.DataFrame()

    frames = []
    for parquet_file in sorted(parquet_root.rglob("*.parquet")):
        try:
            df = pd.read_parquet(parquet_file)
            frames.append(df)
        except Exception as e:
            logger.warning(f"Cannot read {parquet_file}: {e}")

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    logger.info(f"Loaded {len(combined)} rows from {len(frames)} Parquet files")
    return combined


def prepare_data(df: pd.DataFrame) -> tuple:
    """Chuẩn bị features/target từ DataFrame, trả về X_train/X_test/y_train/y_test."""
    # gender_enc: nếu chưa có thì tính từ gender
    if "gender_enc" not in df.columns and "gender" in df.columns:
        le = LabelEncoder()
        df["gender_enc"] = le.fit_transform(df["gender"].fillna("F"))

    for col in FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # icu_actual từ Parquet, icu_admission từ CSV
    target_col = "icu_actual" if "icu_actual" in df.columns else TARGET
    if target_col not in df.columns:
        logger.warning(f"Target column '{target_col}' not found")
        return None, None, None, None

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=FEATURES + [target_col])

    if len(df) < 100:
        logger.warning(f"Not enough data after dropna: {len(df)} rows")
        return None, None, None, None

    X = df[FEATURES]
    y = df[target_col].astype(int)

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def retrain(trigger_info: dict) -> bool:
    """
    Train model mới từ dữ liệu Parquet + CSV gốc.
    Trả về True nếu model mới được register thành công.
    """
    logger.info("Starting retrain...")

    # 1. Load data
    parquet_df = load_parquet_data()
    csv_df     = pd.DataFrame()
    try:
        csv_df = pd.read_csv(FALLBACK_CSV)
        le = LabelEncoder()
        csv_df["gender_enc"] = le.fit_transform(csv_df["gender"].fillna("F"))
        logger.info(f"Fallback CSV loaded: {len(csv_df)} rows")
    except Exception as e:
        logger.warning(f"Cannot load fallback CSV: {e}")

    # Merge: ưu tiên dữ liệu Parquet (stream thực tế), bổ sung CSV nếu cần
    if len(parquet_df) >= MIN_PARQUET_ROWS:
        combined = pd.concat([parquet_df, csv_df], ignore_index=True)
        data_source = f"parquet({len(parquet_df)}) + csv({len(csv_df)})"
    else:
        combined = csv_df
        data_source = f"csv_only({len(csv_df)})"

    logger.info(f"Training data source: {data_source} — total {len(combined)} rows")

    X_train, X_test, y_train, y_test = prepare_data(combined)
    if X_train is None:
        logger.error("Data preparation failed, aborting retrain")
        return False

    logger.info(f"Train={len(X_train)} | Test={len(X_test)}")

    # 2. Get current model baseline
    current_auc = get_current_model_auc()
    logger.info(f"Current model ROC-AUC baseline: {current_auc:.4f}")

    # 3. Train
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    run_name = f"retrain-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    with mlflow.start_run(run_name=run_name) as run:
        # Log params + trigger context
        mlflow.log_params(RF_PARAMS)
        mlflow.log_param("data_source",    data_source)
        mlflow.log_param("trigger",        "drift_auto")
        mlflow.log_param("drift_share",    trigger_info.get("drift_share"))
        mlflow.log_param("features_drifted", trigger_info.get("features_drifted"))

        # Train model
        model = RandomForestClassifier(**RF_PARAMS)
        model.fit(X_train, y_train)

        # Evaluate
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        mlflow.log_metric("accuracy",     acc)
        mlflow.log_metric("roc_auc",      auc)
        mlflow.log_metric("current_auc",  current_auc)
        mlflow.log_metric("auc_delta",    auc - current_auc)

        logger.info(f"New model — Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")

        # 4. Chỉ register nếu model mới đủ tốt hơn
        if auc < current_auc - MIN_IMPROVEMENT:
            logger.warning(
                f"New model AUC ({auc:.4f}) worse than current ({current_auc:.4f}) "
                f"by {current_auc - auc:.4f}. Skipping registration."
            )
            mlflow.set_tag("registration", "skipped_worse_model")
            return False

        # 5. Register version mới
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            input_example=X_train.iloc[:3],
        )
        mlflow.set_tag("registration", "success")
        mlflow.set_tag("retrain_trigger", "drift_auto")

        logger.info(
            f"New model registered: '{MODEL_NAME}' | "
            f"AUC {current_auc:.4f} → {auc:.4f} (delta={auc-current_auc:+.4f})"
        )

    return True


# ── Main polling loop ──────────────────────────────────────────────────────────

def run():
    logger.info(
        f"Retrain Worker started | "
        f"poll_interval={POLL_INTERVAL}s | "
        f"drift_threshold={DRIFT_THRESHOLD:.0%} | "
        f"min_improvement={MIN_IMPROVEMENT:.3f}"
    )
    retrain_count = 0

    while True:
        try:
            result = check_drift()

            if result is None:
                logger.info("Drift check skipped (API unavailable or not enough data)")

            elif not result.get("drift_detected"):
                drift_share = result.get("drift_share", 0)
                logger.info(
                    f"No drift detected | drift_share={drift_share:.1%} | "
                    f"features_drifted={result.get('features_drifted', 0)}/{len(result.get('feature_scores', {}))}"
                )

            else:
                drift_share = result.get("drift_share", 0)
                logger.warning(
                    f"Drift detected! drift_share={drift_share:.1%} | "
                    f"features_drifted={result.get('features_drifted')} | "
                    f"top drifted: {_top_drifted(result)}"
                )

                if drift_share >= DRIFT_THRESHOLD:
                    logger.warning(
                        f"Drift share {drift_share:.1%} >= threshold {DRIFT_THRESHOLD:.0%} — "
                        f"triggering retrain..."
                    )
                    success = retrain(result)
                    if success:
                        retrain_count += 1
                        logger.info(f"Retrain #{retrain_count} completed successfully")
                    else:
                        logger.warning("Retrain completed but model was not registered")
                else:
                    logger.info(
                        f"Drift share {drift_share:.1%} below threshold {DRIFT_THRESHOLD:.0%} — "
                        f"monitoring, no retrain yet"
                    )

        except KeyboardInterrupt:
            logger.info(f"Retrain Worker stopped. Total retrains: {retrain_count}")
            break
        except Exception as e:
            logger.error(f"Unexpected error: {e}")

        time.sleep(POLL_INTERVAL)


def _top_drifted(result: dict, n: int = 3) -> str:
    scores = result.get("feature_scores", {})
    top = sorted(scores.items(), key=lambda x: -x[1])[:n]
    return ", ".join(f"{k}={v:.3f}" for k, v in top)


if __name__ == "__main__":
    run()