"""Day 1 Data Ingestion & Feature Pipeline for LogPulse.

Parses OpenStack and BGL raw logs into a unified schema (data/processed/unified_logs.csv)
and aggregates 5-minute rolling health metrics (data/processed/metrics_5min.csv).
"""

from __future__ import annotations

import io
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Set, Tuple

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
HDFS_LINE_RE = re.compile(
    r"^(\d{6})\s+(\d{6})\s+\d+\s+(INFO|WARN|WARNING|ERROR|FATAL|CRITICAL|SEVERE|DEBUG)\s+([^:\s]+):\s*(.*)$",
    re.IGNORECASE,
)
GENERIC_TS_RE = re.compile(
    r"(\d{4}[-/]\d{2}[-/]\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)"
)
SYSLOG_TS_RE = re.compile(
    r"^([A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+(\S+)\s+([^:\s\[]+)(?:\[\d+\])?:\s*(.*)$"
)
APACHE_TS_RE = re.compile(
    r"\[(\d{2}/[A-Z][a-z]{2}/\d{4}:\d{2}:\d{2}:\d{2})"
)
GENERIC_LEVEL_RE = re.compile(
    r"\b(CRITICAL|FATAL|SEVERE|ERROR|WARNING|WARN|INFO|DEBUG|ALERT|EMERGENCY)\b",
    re.IGNORECASE,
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


def _parse_bgl_line(raw_line: str, dataset_name: str = "bgl") -> Dict | None:
    """Parse one BGL log line if it matches BGL's 9+ column structure."""
    parts = raw_line.rstrip("\r\n").split(None, 9)
    if len(parts) < 9:
        return None
    raw_ts = parts[4]
    if not re.match(r"^\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}", raw_ts):
        return None
    ts = f"{raw_ts[:10]} {raw_ts[11:13]}:{raw_ts[14:16]}:{raw_ts[17:]}"
    service = f"{parts[6]}.{parts[7]}"
    level = parts[8].upper()
    is_error = 1 if level in ERROR_LEVELS else 0
    label = 0 if parts[0] == "-" else 1
    message = parts[9].strip()[:MAX_MSG_LEN] if len(parts) > 9 else ""
    return {
        "dataset": dataset_name,
        "timestamp": ts,
        "service": service,
        "level": level,
        "is_error": is_error,
        "label": label,
        "raw_message": message,
    }


def process_uploaded_log(
    file_bytes: bytes,
    filename: str,
    dataset_name: str = "custom_upload",
    max_rows: int = 50000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Parse an uploaded .log, .txt, or .csv file into unified_logs and metrics_5min schemas."""
    ds = (dataset_name or "custom_upload").strip().lower()
    ext = Path(filename or "upload.log").suffix.lower()

    if ext == ".csv":
        df_in = pd.read_csv(io.BytesIO(file_bytes))
        if len(df_in) > max_rows:
            df_in = df_in.head(max_rows).copy()
        col_map = {str(c).strip().lower(): c for c in df_in.columns}

        def _pick(*names: str) -> pd.Series | None:
            for n in names:
                if n in col_map:
                    return df_in[col_map[n]]
            return None

        ts_col = _pick("timestamp", "time", "datetime", "date", "time_bucket")
        svc_col = _pick("service", "component", "logger", "module", "source")
        lvl_col = _pick("level", "severity", "log_level", "status")
        msg_col = _pick("raw_message", "message", "msg", "log", "content", "event")
        err_col = _pick("is_error", "error")
        lbl_col = _pick("label", "anomaly", "is_anomaly")

        base_ts = datetime(2026, 1, 1, 0, 0, 0)
        if ts_col is not None:
            timestamps = ts_col.astype(str).tolist()
        else:
            timestamps = [(base_ts + timedelta(seconds=i * 5)).strftime("%Y-%m-%d %H:%M:%S") for i in range(len(df_in))]

        services = svc_col.fillna("app.service").astype(str).tolist() if svc_col is not None else ["app.service"] * len(df_in)
        if msg_col is not None:
            messages = msg_col.fillna("").astype(str).str.slice(0, MAX_MSG_LEN).tolist()
        else:
            messages = [
                " | ".join(f"{k}={v}" for k, v in row.items())[:MAX_MSG_LEN]
                for row in df_in.to_dict(orient="records")
            ]

        if lvl_col is not None:
            levels = lvl_col.fillna("INFO").astype(str).str.upper().tolist()
        else:
            levels = []
            for m in messages:
                lm = GENERIC_LEVEL_RE.search(m)
                levels.append(lm.group(1).upper() if lm else "INFO")

        if err_col is not None:
            is_errors = pd.to_numeric(err_col, errors="coerce").fillna(0).astype(int).clip(0, 1).tolist()
        else:
            is_errors = [
                1 if (lvl in ERROR_LEVELS or any(k in msg.lower() for k in ("error", "exception", "fatal", "failed"))) else 0
                for lvl, msg in zip(levels, messages)
            ]

        if lbl_col is not None:
            labels = pd.to_numeric(lbl_col, errors="coerce").fillna(0).astype(int).clip(0, 1).tolist()
        else:
            labels = list(is_errors)

        logs_df = pd.DataFrame(
            {
                "dataset": ds,
                "timestamp": timestamps,
                "service": services,
                "level": levels,
                "is_error": is_errors,
                "label": labels,
                "raw_message": messages,
            }
        )
    else:
        text = file_bytes.decode("utf-8", errors="replace")
        rows: List[Dict] = []
        base_ts = datetime(2026, 1, 1, 0, 0, 0)
        for idx, raw_line in enumerate(text.splitlines()):
            if len(rows) >= max_rows:
                break
            line = raw_line.strip()
            if not line:
                continue

            m_os = OPENSTACK_LINE_RE.match(line)
            if m_os:
                _, ts, level_raw, service, message = m_os.groups()
                level = level_raw.upper()
                rows.append(
                    {
                        "dataset": ds,
                        "timestamp": ts,
                        "service": service,
                        "level": level,
                        "is_error": 1 if level in ERROR_LEVELS else 0,
                        "label": 1 if level in ERROR_LEVELS else 0,
                        "raw_message": message.strip()[:MAX_MSG_LEN],
                    }
                )
                continue

            bgl_row = _parse_bgl_line(line, dataset_name=ds)
            if bgl_row is not None:
                rows.append(bgl_row)
                continue

            m_hdfs = HDFS_LINE_RE.match(line)
            if m_hdfs:
                d_str, t_str, level_raw, service, message = m_hdfs.groups()
                ts = f"20{d_str[:2]}-{d_str[2:4]}-{d_str[4:6]} {t_str[:2]}:{t_str[2:4]}:{t_str[4:6]}"
                level = level_raw.upper()
                if level == "WARN":
                    level = "WARNING"
                rows.append(
                    {
                        "dataset": ds,
                        "timestamp": ts,
                        "service": service,
                        "level": level,
                        "is_error": 1 if level in ERROR_LEVELS else 0,
                        "label": 1 if level in ERROR_LEVELS else 0,
                        "raw_message": message.strip()[:MAX_MSG_LEN],
                    }
                )
                continue

            m_sys = SYSLOG_TS_RE.match(line)
            if m_sys:
                ts_raw, _host, service, message = m_sys.groups()
                parsed_sys = pd.to_datetime(f"2026 {ts_raw}", format="%Y %b %d %H:%M:%S", errors="coerce")
                ts = parsed_sys.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(parsed_sys) else (base_ts + timedelta(seconds=idx * 5)).strftime("%Y-%m-%d %H:%M:%S")
                m_lvl = GENERIC_LEVEL_RE.search(message)
                level = m_lvl.group(1).upper() if m_lvl else "INFO"
                if level == "WARN":
                    level = "WARNING"
                is_err = 1 if (level in ERROR_LEVELS or any(k in message.lower() for k in ("error", "exception", "fail", "timeout", "panic"))) else 0
                rows.append(
                    {
                        "dataset": ds,
                        "timestamp": ts,
                        "service": service,
                        "level": level,
                        "is_error": is_err,
                        "label": is_err,
                        "raw_message": message.strip()[:MAX_MSG_LEN],
                    }
                )
                continue

            m_ts = GENERIC_TS_RE.search(line)
            m_ap = APACHE_TS_RE.search(line) if not m_ts else None
            if m_ts:
                ts = m_ts.group(1).replace("/", "-").replace("T", " ").replace(",", ".")
            elif m_ap:
                parsed_ap = pd.to_datetime(m_ap.group(1), format="%d/%b/%Y:%H:%M:%S", errors="coerce")
                ts = parsed_ap.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(parsed_ap) else (base_ts + timedelta(seconds=idx * 5)).strftime("%Y-%m-%d %H:%M:%S")
            else:
                ts = (base_ts + timedelta(seconds=idx * 5)).strftime("%Y-%m-%d %H:%M:%S")

            m_lvl = GENERIC_LEVEL_RE.search(line)
            level = m_lvl.group(1).upper() if m_lvl else "INFO"
            if level == "WARN":
                level = "WARNING"

            m_svc = re.search(r"\b([a-zA-Z_][\w.-]{2,40}):\s", line)
            service = m_svc.group(1) if m_svc else "uploaded.service"
            is_err = 1 if (level in ERROR_LEVELS or any(k in line.lower() for k in ("exception", "traceback", "failed", "timeout"))) else 0

            rows.append(
                {
                    "dataset": ds,
                    "timestamp": ts,
                    "service": service,
                    "level": level,
                    "is_error": is_err,
                    "label": is_err,
                    "raw_message": line[:MAX_MSG_LEN],
                }
            )

        logs_df = pd.DataFrame(rows)

    if logs_df.empty:
        empty_logs = pd.DataFrame(columns=UNIFIED_LOG_COLUMNS)
        empty_metrics = pd.DataFrame(columns=METRICS_COLUMNS)
        return empty_logs, empty_metrics

    # Ensure every timestamp parses cleanly so no uploaded rows get dropped
    parsed_dt = pd.to_datetime(logs_df["timestamp"], format="mixed", errors="coerce")
    if parsed_dt.isna().any():
        base_ts = datetime(2026, 1, 1, 0, 0, 0)
        fallback_ts = [(base_ts + timedelta(seconds=i * 5)).strftime("%Y-%m-%d %H:%M:%S") for i in range(len(logs_df))]
        logs_df["timestamp"] = [
            dt_val.strftime("%Y-%m-%d %H:%M:%S.%f")[:23] if pd.notna(dt_val) else fb
            for dt_val, fb in zip(parsed_dt, fallback_ts)
        ]
        parsed_dt = pd.to_datetime(logs_df["timestamp"], format="mixed", errors="coerce")

    logs_df = logs_df.sort_values(["dataset", "timestamp"]).reset_index(drop=True)
    logs_df.insert(0, "log_id", [f"log_{i:06d}" for i in range(1, len(logs_df) + 1)])
    logs_df = logs_df[UNIFIED_LOG_COLUMNS]

    span_minutes = (parsed_dt.max() - parsed_dt.min()).total_seconds() / 60.0 if len(parsed_dt) else 0.0
    freq = "1min" if 0 < span_minutes < 10.0 else "5min"
    metrics_df = build_metrics_5min(logs_df, freq=freq)
    return logs_df, metrics_df


def build_metrics_5min(df: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """Aggregate unified logs into rolling health metrics (5min default, 1min for short uploads)."""
    work = df.copy()
    dt = pd.to_datetime(work["timestamp"], format="mixed", errors="coerce")
    work = work.loc[dt.notna()].copy()
    work["time_bucket"] = dt.loc[dt.notna()].dt.floor(freq).dt.strftime("%Y-%m-%d %H:%M:%S")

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
