"""Agent 1 — Anomaly Detection for LogPulse.

Combines a causal clean-baseline rolling Z-score spike detector on ``error_rate``
with ``scikit-learn`` ``IsolationForest`` on
``[total_logs, error_count, error_rate, unique_services]`` per dataset to
distinguish genuine error anomalies from normal traffic volume spikes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.schemas import (  # noqa: E402
    ANOMALIES_PATH,
    METRICS_PATH,
    UNIFIED_LOGS_PATH,
    AnomalyRecord,
)

FEATURE_COLUMNS = ["total_logs", "error_count", "error_rate", "unique_services"]
ROLLING_WINDOW = 10
Z_THRESHOLD = 3.0
MIN_ERROR_RATE_STD = 0.002
CLEAN_BASELINE_MAX_ERROR_RATE = 0.01
EVIDENCE_LOG_COUNT = 3


def _compute_clean_rolling_zscores(error_rates: np.ndarray) -> np.ndarray:
    """Compute causal rolling Z-scores while keeping prior spikes out of the baseline."""
    clean_history: List[float] = []
    z_scores = np.zeros(len(error_rates), dtype=float)

    for idx, rate in enumerate(error_rates):
        if not clean_history:
            baseline_mean = 0.0
            baseline_std = MIN_ERROR_RATE_STD
        else:
            window = clean_history[-ROLLING_WINDOW:]
            baseline_mean = float(np.mean(window))
            baseline_std = float(max(np.std(window), MIN_ERROR_RATE_STD))

        z = (float(rate) - baseline_mean) / baseline_std if rate > baseline_mean else 0.0
        z_scores[idx] = z

        # Keep clean windows in the rolling baseline so sustained outages don't mask themselves.
        if z < Z_THRESHOLD and float(rate) <= CLEAN_BASELINE_MAX_ERROR_RATE:
            clean_history.append(float(rate))

    return z_scores


def _run_isolation_forest(group: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Fit IsolationForest per dataset on 5-min feature vectors."""
    if len(group) < 2:
        return np.zeros(len(group), dtype=bool), np.zeros(len(group), dtype=float)

    features = group[FEATURE_COLUMNS].to_numpy(dtype=float)
    scaled = StandardScaler().fit_transform(features)

    model = IsolationForest(contamination="auto", random_state=42)
    preds = model.fit_predict(scaled)
    # Higher positive value means stronger multivariate isolation outlier.
    outlier_strength = -model.decision_function(scaled)
    return preds == -1, outlier_strength


def _compute_severity_score(
    *,
    error_rate: float,
    error_count: int,
    max_error_count: int,
    z_score: float,
    iso_strength: float,
) -> float:
    """Compute a calibrated 0-100 severity score for an anomalous bucket."""
    rate_score = 40.0 * min((max(error_rate, 0.0) / 0.5) ** 0.5, 1.0)
    denom = float(np.log1p(max(max_error_count, 100)))
    count_score = 30.0 * min(float(np.log1p(max(error_count, 0))) / denom, 1.0)
    z_score_pts = 15.0 * min(max(z_score, 0.0) / 25.0, 1.0)
    iso_pts = 15.0 * min(max(iso_strength, 0.0) / 0.20, 1.0)

    total = rate_score + count_score + z_score_pts + iso_pts
    return round(float(min(max(total, 0.0), 100.0)), 2)


def _extract_window_context(
    window_logs: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """Return affected services and up to 3 exact raw_message evidence strings."""
    if window_logs.empty:
        return [], []

    error_rows = window_logs.loc[window_logs["is_error"] == 1]
    label_rows = window_logs.loc[window_logs["label"] == 1]

    if not error_rows.empty:
        affected_services = (
            error_rows["service"].value_counts().index.astype(str).tolist()
        )
    elif not label_rows.empty:
        affected_services = (
            label_rows["service"].value_counts().index.astype(str).tolist()
        )
    else:
        affected_services = (
            window_logs["service"].value_counts().index.astype(str).tolist()[:5]
        )

    evidence: List[str] = []
    seen = set()

    for subset in (error_rows, label_rows, window_logs):
        for msg in subset["raw_message"].dropna().astype(str):
            if msg and msg not in seen:
                seen.add(msg)
                evidence.append(msg)
                if len(evidence) >= EVIDENCE_LOG_COUNT:
                    return affected_services, evidence

    # Pad to 3 exact window messages if fewer than 3 distinct messages exist.
    fallback_pool = error_rows if not error_rows.empty else window_logs
    for msg in fallback_pool["raw_message"].dropna().astype(str):
        if msg:
            evidence.append(msg)
            if len(evidence) >= EVIDENCE_LOG_COUNT:
                break

    return affected_services, evidence[:EVIDENCE_LOG_COUNT]


def _build_reason(
    *,
    error_rate: float,
    error_count: int,
    total_logs: int,
    z_score: float,
    iso_strength: float,
    affected_services: List[str],
) -> str:
    """Create a concise human-readable explanation of the detected anomaly."""
    svc_text = ", ".join(affected_services[:3]) if affected_services else "unknown service"
    return (
        f"Error rate surged to {error_rate * 100:.2f}% ({error_count}/{total_logs} logs) "
        f"on {svc_text}; rolling Z-score={z_score:.2f} (>={Z_THRESHOLD:.1f}) and "
        f"IsolationForest outlier score={iso_strength:.3f} confirm a genuine anomaly "
        f"rather than a normal traffic spike."
    )


def run_anomaly_detection(
    metrics_path: str | Path = METRICS_PATH,
    unified_logs_path: str | Path = UNIFIED_LOGS_PATH,
    output_path: str | Path = ANOMALIES_PATH,
) -> List[Dict]:
    """Detect anomalous 5-minute windows across datasets and write anomalies.json."""
    metrics_file = Path(metrics_path)
    if not metrics_file.is_absolute():
        metrics_file = REPO_ROOT / metrics_file

    logs_file = Path(unified_logs_path)
    if not logs_file.is_absolute():
        logs_file = REPO_ROOT / logs_file

    out_file = Path(output_path)
    if not out_file.is_absolute():
        out_file = REPO_ROOT / out_file

    metrics_df = pd.read_csv(metrics_file)
    logs_df = pd.read_csv(logs_file)

    dt = pd.to_datetime(logs_df["timestamp"], format="mixed", errors="coerce")
    logs_df = logs_df.loc[dt.notna()].copy()
    logs_df["time_bucket"] = (
        dt.loc[dt.notna()].dt.floor("5min").dt.strftime("%Y-%m-%d %H:%M:%S")
    )

    records: List[Dict] = []

    for dataset_name in sorted(metrics_df["dataset"].dropna().unique().tolist()):
        group = (
            metrics_df.loc[metrics_df["dataset"] == dataset_name]
            .sort_values("time_bucket")
            .reset_index(drop=True)
        )
        if group.empty:
            continue

        z_scores = _compute_clean_rolling_zscores(
            group["error_rate"].to_numpy(dtype=float)
        )
        iso_flags, iso_strengths = _run_isolation_forest(group)
        max_error_count = int(group["error_count"].max()) if len(group) else 100

        ds_logs = logs_df.loc[logs_df["dataset"] == dataset_name]
        seq = 0

        for idx, row in enumerate(group.to_dict(orient="records")):
            error_count = int(row["error_count"])
            error_rate = float(row["error_rate"])
            total_logs = int(row["total_logs"])
            time_bucket = str(row["time_bucket"])
            z_score = float(z_scores[idx])
            is_iso_outlier = bool(iso_flags[idx])
            iso_strength = float(iso_strengths[idx])

            # Require both an active error-rate Z-score spike and IsolationForest outlier
            # so zero-error traffic volume bursts are not misclassified as anomalies.
            if error_count <= 0 or z_score < Z_THRESHOLD or not is_iso_outlier:
                continue

            seq += 1
            window_logs = ds_logs.loc[ds_logs["time_bucket"] == time_bucket]
            affected_services, evidence_logs = _extract_window_context(window_logs)

            severity_score = _compute_severity_score(
                error_rate=error_rate,
                error_count=error_count,
                max_error_count=max_error_count,
                z_score=z_score,
                iso_strength=iso_strength,
            )

            reason = _build_reason(
                error_rate=error_rate,
                error_count=error_count,
                total_logs=total_logs,
                z_score=z_score,
                iso_strength=iso_strength,
                affected_services=affected_services,
            )

            record = AnomalyRecord(
                anomaly_id=f"anom_{dataset_name}_{seq:03d}",
                dataset=str(dataset_name),
                time_bucket=time_bucket,
                severity_score=severity_score,
                affected_services=affected_services,
                reason=reason,
                evidence_logs=evidence_logs,
            )
            records.append(record.model_dump())

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    detected = run_anomaly_detection()
    print(f"Detected {len(detected)} anomalies -> {ANOMALIES_PATH}")
