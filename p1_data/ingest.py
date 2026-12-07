"""Day 1 Data Ingestion & Feature Pipeline for LogPulse.

Parses OpenStack and BGL raw logs into a unified schema (data/processed/unified_logs.csv)
and aggregates 5-minute rolling health metrics (data/processed/metrics_5min.csv).
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd

# Ensure repository root is importable when running `python p1_data/ingest.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.schemas import (  # noqa: E402
    METRICS_COLUMNS,
    METRICS_PATH,
    UNIFIED_LOG_COLUMNS,
    UNIFIED_LOGS_PATH,
    MetricBucket,
    UnifiedLogRow,
)

ERROR_LEVELS = {"ERROR", "FATAL", "CRITICAL", "SEVERE", "ALERT", "EMERGENCY"}

OPENSTACK_DIR = REPO_ROOT / "data" / "raw" / "openstack"
BGL_LOG_PATH = REPO_ROOT / "data" / "raw" / "bgl" / "BGL.log"

OPENSTACK_LINE_RE = re.compile(
    r"^(\S+)\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s+\d+\s+(\S+)\s+(\S+)\s+(?:\[.*?\]\s+)?(.*)$"
)
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

# Target ~60,000 representative rows across normal and failure periods (< 15 MB CSV)
OPENSTACK_NORMAL1_SLICE = (24000, 30000)  # 6,000 lines incl. ERROR traceback window
OPENSTACK_NORMAL2_SLICE = (8000, 14000)   # 6,000 lines incl. ERROR/CRITICAL window
BGL_SAMPLE_ROWS = 30000                   # 30,000 lines spanning normal + APPREAD/FATAL burst
MAX_MSG_LEN = 240


def load_openstack_anomaly_ids(labels_path: Path) -> Set[str]:
    """Extract anomalous VM instance UUIDs from anomaly_labels.txt if available."""
    if not labels_path.exists():
        return set()
    text = labels_path.read_text(encoding="utf-8", errors="replace")
    return set(UUID_RE.findall(text))


def parse_openstack_file(
    path: Path,
    *,
    is_abnormal_file: bool,
    anomaly_ids: Set[str],
    start_line: int = 0,
    end_line: int | None = None,
) -> List[Dict]:
    """Parse an OpenStack log file (or contiguous line slice) into normalized records."""
    if not path.exists():
        return []

    rows: List[Dict] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for idx, raw_line in enumerate(f):
            if idx < start_line:
                continue
            if end_line is not None and idx >= end_line:
                break

            line = raw_line.rstrip("\r\n")
            match = OPENSTACK_LINE_RE.match(line)
            if not match:
                continue

            _, ts, level_raw, service, message = match.groups()
            level = level_raw.upper()
            is_error = 1 if level in ERROR_LEVELS else 0

            if is_abnormal_file:
                label = 1 if (not anomaly_ids or any(uid in line for uid in anomaly_ids)) else 0
            else:
                label = 0

            rows.append(
                {
                    "dataset": "openstack",
                    "timestamp": ts,
                    "service": service,
                    "level": level,
                    "is_error": is_error,
                    "label": label,
                    "raw_message": message.strip()[:MAX_MSG_LEN],
                }
            )
    return rows


def parse_bgl_file(path: Path, max_rows: int = BGL_SAMPLE_ROWS) -> List[Dict]:
    """Parse a representative BGL.log slice spanning normal and alert periods."""
    if not path.exists():
        return []

    rows: List[Dict] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            if len(rows) >= max_rows:
                break

            parts = raw_line.rstrip("\r\n").split(None, 9)
            if len(parts) < 9:
                continue

            alert_tag = parts[0]
            raw_ts = parts[4]
            # Convert YYYY-MM-DD-HH.MM.SS.ffffff -> YYYY-MM-DD HH:MM:SS.ffffff
            if len(raw_ts) >= 19 and raw_ts[10] == "-":
                ts = f"{raw_ts[:10]} {raw_ts[11:13]}:{raw_ts[14:16]}:{raw_ts[17:]}"
            else:
                ts = raw_ts

            service = f"{parts[6]}.{parts[7]}"
            level = parts[8].upper()
            is_error = 1 if level in ERROR_LEVELS else 0
            label = 0 if alert_tag == "-" else 1
            message = parts[9].strip()[:MAX_MSG_LEN] if len(parts) > 9 else ""

            rows.append(
                {
                    "dataset": "bgl",
                    "timestamp": ts,
                    "service": service,
                    "level": level,
                    "is_error": is_error,
                    "label": label,
                    "raw_message": message,
                }
            )
    return rows


def build_metrics_5min(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate unified logs into 5-minute health metrics per dataset."""
    work = df.copy()
    dt = pd.to_datetime(work["timestamp"], format="mixed", errors="coerce")
    work = work.loc[dt.notna()].copy()
    work["time_bucket"] = dt.loc[dt.notna()].dt.floor("5min").dt.strftime("%Y-%m-%d %H:%M:%S")

    grouped = (
        work.groupby(["dataset", "time_bucket"], as_index=False)
        .agg(
            total_logs=("log_id", "count"),
            error_count=("is_error", "sum"),
            unique_services=("service", "nunique"),
            true_anomaly_count=("label", "sum"),
        )
        .sort_values(["dataset", "time_bucket"])
        .reset_index(drop=True)
    )
    grouped["error_rate"] = (grouped["error_count"] / grouped["total_logs"]).round(6)
    return grouped[METRICS_COLUMNS]


def validate_outputs(logs_df: pd.DataFrame, metrics_df: pd.DataFrame) -> None:
    """Validate generated records against shared Pydantic schemas."""
    for row in logs_df.head(20).to_dict(orient="records"):
        UnifiedLogRow(**row)
    for row in metrics_df.head(20).to_dict(orient="records"):
        MetricBucket(**row)


def main() -> None:
    anomaly_ids = load_openstack_anomaly_ids(OPENSTACK_DIR / "anomaly_labels.txt")

    openstack_rows: List[Dict] = []
    openstack_rows.extend(
        parse_openstack_file(
            OPENSTACK_DIR / "openstack_normal1.log",
            is_abnormal_file=False,
            anomaly_ids=anomaly_ids,
            start_line=OPENSTACK_NORMAL1_SLICE[0],
            end_line=OPENSTACK_NORMAL1_SLICE[1],
        )
    )
    openstack_rows.extend(
        parse_openstack_file(
            OPENSTACK_DIR / "openstack_normal2.log",
            is_abnormal_file=False,
            anomaly_ids=anomaly_ids,
            start_line=OPENSTACK_NORMAL2_SLICE[0],
            end_line=OPENSTACK_NORMAL2_SLICE[1],
        )
    )
    openstack_rows.extend(
        parse_openstack_file(
            OPENSTACK_DIR / "openstack_abnormal.log",
            is_abnormal_file=True,
            anomaly_ids=anomaly_ids,
        )
    )

    bgl_rows = parse_bgl_file(BGL_LOG_PATH, max_rows=BGL_SAMPLE_ROWS)

    all_rows = openstack_rows + bgl_rows
    logs_df = pd.DataFrame(all_rows)
    logs_df = logs_df.sort_values(["dataset", "timestamp"]).reset_index(drop=True)
    logs_df.insert(0, "log_id", [f"log_{i:06d}" for i in range(1, len(logs_df) + 1)])
    logs_df = logs_df[UNIFIED_LOG_COLUMNS]

    metrics_df = build_metrics_5min(logs_df)
    validate_outputs(logs_df, metrics_df)

    unified_out = REPO_ROOT / UNIFIED_LOGS_PATH
    metrics_out = REPO_ROOT / METRICS_PATH
    unified_out.parent.mkdir(parents=True, exist_ok=True)

    logs_df.to_csv(unified_out, index=False)
    metrics_df.to_csv(metrics_out, index=False)

    unified_mb = unified_out.stat().st_size / (1024 * 1024)
    metrics_mb = metrics_out.stat().st_size / (1024 * 1024)

    print(f"Saved {unified_out} ({len(logs_df):,} rows, {unified_mb:.2f} MB)")
    print(f"Saved {metrics_out} ({len(metrics_df):,} buckets, {metrics_mb:.4f} MB)")
    print("\nDataset breakdown:")
    summary = logs_df.groupby("dataset").agg(
        rows=("log_id", "count"),
        errors=("is_error", "sum"),
        anomalies=("label", "sum"),
        services=("service", "nunique"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
