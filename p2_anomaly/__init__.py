"""P2 Anomaly Detection & Predictive Risk Forecasting package for LogPulse."""

from p2_anomaly.detector import run_anomaly_detection
from p2_anomaly.predictor import run_failure_prediction

__all__ = [
    "run_anomaly_detection",
    "run_failure_prediction",
]
