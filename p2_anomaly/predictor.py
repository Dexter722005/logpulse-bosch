"""Agent 2 — Predictive Failure Risk & Time-to-Failure Forecasting for LogPulse.

Analyzes trailing 5-minute buckets of ``error_rate`` and ``error_count`` per dataset
using ``numpy.polyfit`` linear trend estimation and exponential moving averages (EMA)
to emit structured predictive risk summaries to ``predictions.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.schemas import (  # noqa: E402
    METRICS_PATH,
    PREDICTIONS_PATH,
    DatasetPrediction,
)

BUCKET_MINUTES = 5.0
TRAILING_BUCKETS = 12
EMA_SPAN = 4
CRITICAL_ERROR_RATE = 0.10
CRITICAL_ERROR_COUNT = 50.0
MIN_SIGNIFICANT_RATE_SLOPE = 2e-4
MIN_SIGNIFICANT_COUNT_SLOPE = 0.25

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def _fit_linear_slope(values: np.ndarray) -> float:
    """Estimate linear trend slope per 5-minute bucket via numpy.polyfit."""
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    slope, _ = np.polyfit(x, values.astype(float), 1)
    return float(slope)


def _classify_risk(failure_probability: float) -> RiskLevel:
    """Map normalized failure probability [0, 1] to canonical RiskLevel."""
    if failure_probability >= 0.75:
        return "CRITICAL"
    if failure_probability >= 0.50:
        return "HIGH"
    if failure_probability >= 0.25:
        return "MEDIUM"
    return "LOW"


def _estimate_time_to_failure(
    *,
    ema_error_rate: float,
    ema_error_count: float,
    rate_slope: float,
    count_slope: float,
    last_error_count: int,
) -> Optional[float]:
    """Estimate minutes until critical error threshold breach, or None if not climbing."""
    if ema_error_rate >= CRITICAL_ERROR_RATE or ema_error_count >= CRITICAL_ERROR_COUNT:
        return 0.0

    # If the trailing window has already stabilized with zero recent errors and no steep climb,
    # avoid projecting spurious distant failures.
    if last_error_count == 0 and rate_slope < MIN_SIGNIFICANT_RATE_SLOPE and count_slope < MIN_SIGNIFICANT_COUNT_SLOPE:
        return None

    estimates: List[float] = []
    if rate_slope >= MIN_SIGNIFICANT_RATE_SLOPE:
        buckets_rate = (CRITICAL_ERROR_RATE - ema_error_rate) / rate_slope
        if buckets_rate >= 0:
            estimates.append(buckets_rate * BUCKET_MINUTES)

    if count_slope >= MIN_SIGNIFICANT_COUNT_SLOPE:
        buckets_count = (CRITICAL_ERROR_COUNT - ema_error_count) / count_slope
        if buckets_count >= 0:
            estimates.append(buckets_count * BUCKET_MINUTES)

    if not estimates:
        return None

    return round(float(min(max(min(estimates), 0.0), 1440.0)), 1)


def _build_drivers(
    *,
    dataset_name: str,
    ema_error_rate: float,
    ema_error_count: float,
    rate_slope: float,
    count_slope: float,
    active_error_buckets: int,
    trailing_len: int,
    max_error_count: int,
    last_error_count: int,
) -> List[str]:
    """Generate plain-English predictive risk drivers for the dataset."""
    drivers: List[str] = [
        (
            f"Trailing EMA error rate is {ema_error_rate * 100:.2f}% "
            f"(EMA error count {ema_error_count:.1f}/bucket across last {trailing_len} buckets)."
        )
    ]

    if active_error_buckets > 0:
        drivers.append(
            f"{active_error_buckets} of {trailing_len} recent 5-min windows recorded errors "
            f"(peak {max_error_count} errors/window)."
        )
    else:
        drivers.append(f"No error bursts observed across the last {trailing_len} 5-min windows.")

    if rate_slope >= MIN_SIGNIFICANT_RATE_SLOPE or count_slope >= MIN_SIGNIFICANT_COUNT_SLOPE:
        drivers.append(
            f"Upward error trajectory detected (rate slope {rate_slope:+.5f}/bucket, "
            f"count slope {count_slope:+.2f}/bucket)."
        )
    elif rate_slope < 0 or count_slope < 0:
        drivers.append(
            f"Error rate trend is decelerating from earlier peaks "
            f"(rate slope {rate_slope:+.5f}/bucket, count slope {count_slope:+.2f}/bucket)."
        )
    else:
        drivers.append(f"{dataset_name} error trajectory is flat/stable.")

    if last_error_count == 0 and active_error_buckets > 0:
        drivers.append("Most recent 5-min window returned to 0 errors, indicating partial recovery.")
    elif last_error_count > 0:
        drivers.append(
            f"Errors remain active in the latest window ({last_error_count} errors observed)."
        )

    return drivers


def predict_failure_from_metrics(metrics_df: pd.DataFrame) -> Dict[str, Dict]:
    """Compute per-dataset failure predictions directly from a metrics DataFrame."""
    predictions: Dict[str, Dict] = {}

    for dataset_name in sorted(metrics_df["dataset"].dropna().unique().tolist()):
        group = (
            metrics_df.loc[metrics_df["dataset"] == dataset_name]
            .sort_values("time_bucket")
            .reset_index(drop=True)
        )
        if group.empty:
            continue

        tail = group.tail(TRAILING_BUCKETS).copy()
        trailing_len = len(tail)

        rate_values = tail["error_rate"].to_numpy(dtype=float)
        count_values = tail["error_count"].to_numpy(dtype=float)

        rate_slope = _fit_linear_slope(rate_values)
        count_slope = _fit_linear_slope(count_values)

        ema_error_rate = float(
            tail["error_rate"].ewm(span=EMA_SPAN, adjust=False).mean().iloc[-1]
        )
        ema_error_count = float(
            tail["error_count"].ewm(span=EMA_SPAN, adjust=False).mean().iloc[-1]
        )

        active_error_buckets = int((tail["error_count"] > 0).sum())
        persistence_ratio = active_error_buckets / max(trailing_len, 1)
        max_error_count = int(tail["error_count"].max())
        last_error_count = int(tail["error_count"].iloc[-1])

        ema_rate_score = min(max(ema_error_rate / 0.05, 0.0), 1.0)
        ema_count_score = min(max(ema_error_count / 25.0, 0.0), 1.0)
        slope_score = min(
            max(rate_slope / 0.02, count_slope / 10.0, 0.0),
            1.0,
        )
        burst_intensity = min(max(max_error_count / 100.0, 0.0), 1.0)

        failure_probability = round(
            float(
                min(
                    max(
                        0.30 * ema_rate_score
                        + 0.25 * ema_count_score
                        + 0.25 * persistence_ratio
                        + 0.10 * slope_score
                        + 0.10 * burst_intensity,
                        0.0,
                    ),
                    1.0,
                )
            ),
            4,
        )

        risk_level = _classify_risk(failure_probability)
        time_to_failure = _estimate_time_to_failure(
            ema_error_rate=ema_error_rate,
            ema_error_count=ema_error_count,
            rate_slope=rate_slope,
            count_slope=count_slope,
            last_error_count=last_error_count,
        )

        drivers = _build_drivers(
            dataset_name=str(dataset_name),
            ema_error_rate=ema_error_rate,
            ema_error_count=ema_error_count,
            rate_slope=rate_slope,
            count_slope=count_slope,
            active_error_buckets=active_error_buckets,
            trailing_len=trailing_len,
            max_error_count=max_error_count,
            last_error_count=last_error_count,
        )

        prediction = DatasetPrediction(
            risk_level=risk_level,
            failure_probability=failure_probability,
            time_to_failure_minutes=time_to_failure,
            trend_slope=round(rate_slope, 6),
            drivers=drivers,
        )
        predictions[str(dataset_name)] = prediction.model_dump()

    return predictions


def run_failure_prediction(
    metrics_path: str | Path = METRICS_PATH,
    output_path: str | Path = PREDICTIONS_PATH,
) -> Dict[str, Dict]:
    """Forecast per-dataset failure risk and write predictions.json."""
    metrics_file = Path(metrics_path)
    if not metrics_file.is_absolute():
        metrics_file = REPO_ROOT / metrics_file

    out_file = Path(output_path)
    if not out_file.is_absolute():
        out_file = REPO_ROOT / out_file

    metrics_df = pd.read_csv(metrics_file)
    predictions = predict_failure_from_metrics(metrics_df)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    return predictions


if __name__ == "__main__":
    results = run_failure_prediction()
    print(f"Generated predictions for {list(results.keys())} -> {PREDICTIONS_PATH}")
