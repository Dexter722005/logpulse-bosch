"""Single source of truth for LogPulse data paths and Pydantic schemas."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Canonical artifact paths (relative to repository root)
# ---------------------------------------------------------------------------
UNIFIED_LOGS_PATH = "data/processed/unified_logs.csv"
METRICS_PATH = "data/processed/metrics_5min.csv"
ANOMALIES_PATH = "data/processed/anomalies.json"
EVALUATION_METRICS_PATH = "data/processed/evaluation_metrics.json"
PREDICTIONS_PATH = "data/processed/predictions.json"
RCA_GRAPH_PATH = "data/processed/rca_graph.json"
ADVISOR_REPORT_PATH = "data/processed/advisor_report.json"

UNIFIED_LOG_COLUMNS = [
    "log_id",
    "dataset",
    "timestamp",
    "service",
    "level",
    "is_error",
    "label",
    "raw_message",
]

METRICS_COLUMNS = [
    "dataset",
    "time_bucket",
    "total_logs",
    "error_count",
    "error_rate",
    "unique_services",
    "true_anomaly_count",
]


# ---------------------------------------------------------------------------
# P1: Data Ingestion & Feature Pipeline Schemas
# ---------------------------------------------------------------------------
class UnifiedLogRow(BaseModel):
    """Normalized log entry across OpenStack and BGL datasets."""

    log_id: str
    dataset: str
    timestamp: str
    service: str
    level: str
    is_error: int = Field(..., ge=0, le=1)
    label: int = Field(..., ge=0, le=1)
    raw_message: str


class MetricBucket(BaseModel):
    """5-minute aggregated health metrics per dataset."""

    dataset: str
    time_bucket: str
    total_logs: int = Field(..., ge=0)
    error_count: int = Field(..., ge=0)
    error_rate: float = Field(..., ge=0.0, le=1.0)
    unique_services: int = Field(..., ge=0)
    true_anomaly_count: int = Field(..., ge=0)


# ---------------------------------------------------------------------------
# P2: Anomaly Detection & Predictive Risk Schemas
# ---------------------------------------------------------------------------
class AnomalyRecord(BaseModel):
    """Single detected anomaly window emitted to anomalies.json (list of dicts)."""

    anomaly_id: str
    dataset: str
    time_bucket: str
    severity_score: float = Field(..., ge=0.0)
    affected_services: List[str]
    reason: str
    evidence_logs: List[str]
    status: str = "Confirmed Anomaly"


class DatasetPrediction(BaseModel):
    """Predictive failure risk summary per dataset in predictions.json."""

    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    failure_probability: float = Field(..., ge=0.0, le=1.0)
    time_to_failure_minutes: Optional[float] = Field(default=None, ge=0.0)
    trend_slope: float
    drivers: List[str]


# ---------------------------------------------------------------------------
# P3: Root Cause Analysis Graph Schemas
# ---------------------------------------------------------------------------
class RCANode(BaseModel):
    """Service or event node in the RCA dependency/propagation graph."""

    id: str
    label: str
    type: str = "service"
    error_count: int = Field(default=0, ge=0)
    severity: float = Field(default=0.0, ge=0.0)
    is_root_cause: bool = False


class RCAEdge(BaseModel):
    """Directed propagation or correlation edge between nodes."""

    source: str
    target: str
    weight: float = Field(default=1.0, ge=0.0)
    relation: str = "propagates_to"


class TimelineEvent(BaseModel):
    """Chronological incident milestone for RCA timeline visualization."""

    timestamp: str
    service: str
    event: str
    severity: str = "INFO"


class RCAGraph(BaseModel):
    """Per-dataset RCA graph payload in rca_graph.json."""

    nodes: List[RCANode]
    edges: List[RCAEdge]
    root_cause_services: List[str]
    timeline_events: List[TimelineEvent]


# ---------------------------------------------------------------------------
# P4: AI Incident Advisor Schemas
# ---------------------------------------------------------------------------
class AdvisorReport(BaseModel):
    """Per-dataset executive incident report in advisor_report.json."""

    summary: str
    why_happening: str
    recommended_actions: List[str]
    confidence: float = Field(..., ge=0.0, le=1.0)


PredictionsByDataset = Dict[str, DatasetPrediction]
RCAGraphsByDataset = Dict[str, RCAGraph]
AdvisorReportsByDataset = Dict[str, AdvisorReport]
