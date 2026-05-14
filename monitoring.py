"""
Monitoring — Evidently Data Drift Detection

DriftMonitor:
  - Reference dataset: training data (patients_10k_realistic.csv)
  - Current dataset  : records tích lũy từ stream processor
  - Mỗi DRIFT_CHECK_EVERY records: chạy Evidently ColumnDriftReport
  - Kết quả drift score per feature được trả về để ghi vào Prometheus Gauges
"""

import logging
import threading
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DRIFT_CHECK_EVERY = 200     # chạy drift check sau mỗi N records mới
DRIFT_MIN_ROWS    = 50      # cần ít nhất N rows trong current batch
REFERENCE_CSV     = "data/patients_10k_realistic.csv"

NUMERIC_FEATURES = [
    "age", "bmi", "heart_rate", "respiratory_rate", "spo2",
    "temperature", "systolic_bp", "wbc", "hemoglobin",
    "creatinine", "lactate", "platelets",
]


class DriftMonitor:
    """
    Tích lũy records từ stream, định kỳ so sánh với reference data bằng Evidently.

    Cách dùng:
        monitor = DriftMonitor()
        monitor.add(record)          # gọi mỗi khi có record mới
        result = monitor.run_report() # gọi thủ công hoặc qua /drift endpoint
    """

    def __init__(
        self,
        reference_csv: str = REFERENCE_CSV,
        check_every:   int = DRIFT_CHECK_EVERY,
    ):
        self._check_every = check_every
        self._lock        = threading.Lock()
        self._buffer: list[dict] = []
        self._last_result: dict | None = None
        self._report_count = 0

        self._reference = self._load_reference(reference_csv)
        logger.info(
            f"DriftMonitor ready | reference={len(self._reference)} rows | "
            f"check_every={check_every}"
        )

    def _load_reference(self, csv_path: str) -> pd.DataFrame:
        path = Path(csv_path)
        if not path.exists():
            logger.warning(f"Reference CSV not found: {csv_path}")
            return pd.DataFrame(columns=NUMERIC_FEATURES)
        df = pd.read_csv(csv_path, usecols=NUMERIC_FEATURES, nrows=5000)
        df = df.dropna()
        logger.info(f"Reference data loaded: {len(df)} rows from {csv_path}")
        return df

    def add(self, record: dict):
        """Thêm 1 record vào buffer. Tự động chạy drift check sau mỗi DRIFT_CHECK_EVERY records."""
        row = {f: _safe_float(record.get(f)) for f in NUMERIC_FEATURES}
        with self._lock:
            self._buffer.append(row)
            if len(self._buffer) % self._check_every == 0:
                self._auto_check()

    def _auto_check(self):
        result = self._run(list(self._buffer[-self._check_every:]))
        if result:
            self._last_result = result
            detected = result["drift_detected"]
            n_drifted = result["features_drifted"]
            logger.warning(
                f"[DRIFT] report #{self._report_count} | "
                f"drift_detected={detected} | features_drifted={n_drifted}/{len(NUMERIC_FEATURES)}"
            )

    def run_report(self) -> dict | None:
        """Chạy drift report thủ công trên toàn bộ buffer hiện tại. Trả về kết quả."""
        with self._lock:
            current = list(self._buffer)
        return self._run(current)

    def _run(self, current_rows: list[dict]) -> dict | None:
        if len(current_rows) < DRIFT_MIN_ROWS:
            return None
        if self._reference.empty:
            return None

        try:
            from evidently.metrics import ColumnDriftMetric, DatasetDriftMetric
            from evidently.report import Report
        except ImportError:
            logger.error("evidently not installed. Run: pip install evidently")
            return None

        current_df = pd.DataFrame(current_rows, columns=NUMERIC_FEATURES).dropna()
        if len(current_df) < DRIFT_MIN_ROWS:
            return None

        self._report_count += 1
        metrics = [DatasetDriftMetric()] + [
            ColumnDriftMetric(column_name=f) for f in NUMERIC_FEATURES
        ]
        report = Report(metrics=metrics)
        report.run(reference_data=self._reference, current_data=current_df)

        result_dict = report.as_dict()
        metrics_out  = result_dict["metrics"]

        # Dataset-level drift
        dataset_metric = metrics_out[0]["result"]
        drift_detected = dataset_metric["dataset_drift"]
        share_drifted  = dataset_metric["share_of_drifted_columns"]
        n_drifted      = dataset_metric["number_of_drifted_columns"]

        # Per-feature drift scores
        feature_scores: dict[str, float] = {}
        for m in metrics_out[1:]:
            col    = m["result"]["column_name"]
            score  = m["result"].get("drift_score", 0.0)
            feature_scores[col] = round(score, 6)

        return {
            "report_id":      self._report_count,
            "current_rows":   len(current_df),
            "reference_rows": len(self._reference),
            "drift_detected": drift_detected,
            "features_drifted": n_drifted,
            "drift_share":    round(share_drifted, 4),
            "feature_scores": feature_scores,
        }

    @property
    def last_result(self) -> dict | None:
        return self._last_result

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)


def _safe_float(v):
    try:    return float(v)
    except: return None
