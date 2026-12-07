"""LogPulse executive dashboard (P5).

Run from the repository root:
    streamlit run p5_ui/app.py

Reads the processed artifacts written by P1-P4. Every upstream JSON is
optional: when a teammate's output is not merged yet, the dashboard derives a
fallback view from ``metrics_5min.csv`` / ``unified_logs.csv`` instead.
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from shared.schemas import (
        ADVISOR_REPORT_PATH,
        ANOMALIES_PATH,
        METRICS_PATH,
        PREDICTIONS_PATH,
        RCA_GRAPH_PATH,
        UNIFIED_LOGS_PATH,
    )
except Exception:  # pragma: no cover - keeps the UI alive if shared/ moves
    UNIFIED_LOGS_PATH = "data/processed/unified_logs.csv"
    METRICS_PATH = "data/processed/metrics_5min.csv"
    ANOMALIES_PATH = "data/processed/anomalies.json"
    PREDICTIONS_PATH = "data/processed/predictions.json"
    RCA_GRAPH_PATH = "data/processed/rca_graph.json"
    ADVISOR_REPORT_PATH = "data/processed/advisor_report.json"

try:
    import p4_agents  # type: ignore
except Exception:
    p4_agents = None

# Force Streamlit's dark base theme without a repo-level .streamlit/config.toml.
try:
    from streamlit import config as _st_config

    _st_config.set_option("theme.base", "dark")
    _st_config.set_option("theme.primaryColor", "#38bdf8")
    _st_config.set_option("theme.backgroundColor", "#0a0e17")
    _st_config.set_option("theme.secondaryBackgroundColor", "#121a2b")
    _st_config.set_option("theme.textColor", "#e2e8f0")
except Exception:
    pass


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


DATASETS = {"OpenStack": "openstack", "BGL": "bgl"}

C = {
    "bg": "#0a0e17",
    "panel": "#111827",
    "panel2": "#0f1626",
    "border": "#1e293b",
    "text": "#e2e8f0",
    "muted": "#8b9bb4",
    "accent": "#38bdf8",
    "red": "#ef4444",
    "orange": "#f59e0b",
    "yellow": "#eab308",
    "green": "#22c55e",
    "blue": "#3b82f6",
    "violet": "#a78bfa",
}
RISK_COLOR = {"LOW": C["green"], "MEDIUM": C["orange"], "HIGH": "#f97316", "CRITICAL": C["red"]}
ROLE_COLOR = {"root_cause": C["red"], "propagator": C["orange"], "victim": C["blue"], "service": "#64748b"}
ROLE_LABEL = {"root_cause": "Root cause", "propagator": "Propagator", "victim": "Victim", "service": "Service"}

st.set_page_config(
    page_title="LogPulse · Incident Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# The theme option above only reaches the browser on the session's next run.
if "_theme_applied" not in st.session_state:
    st.session_state["_theme_applied"] = True
    st.rerun()


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea {{
    font-family: 'Inter', system-ui, sans-serif;
    font-feature-settings: "tnum" 1, "cv11" 1;
}}
.stApp p, .stMarkdown p {{ font-size: 14px; line-height: 1.55; }}
[data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {{ display: none !important; }}
section[data-testid="stSidebar"] label p {{ font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {C['muted']}; }}
.stApp {{
    background:
        radial-gradient(1200px 600px at 85% -10%, rgba(56,189,248,0.07), transparent 60%),
        radial-gradient(900px 500px at -10% 110%, rgba(167,139,250,0.06), transparent 60%),
        {C['bg']};
    color: {C['text']};
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1480px; }}
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0d1322 0%, #0a0f1b 100%);
    border-right: 1px solid {C['border']};
}}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
h1, h2, h3, h4 {{ color: {C['text']}; letter-spacing: -0.01em; }}
hr {{ border-color: {C['border']} !important; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px; background: {C['panel2']}; padding: 6px; border-radius: 12px;
    border: 1px solid {C['border']};
}}
.stTabs [data-baseweb="tab"] {{
    height: 42px; padding: 0 18px; border-radius: 8px; color: {C['muted']};
    font-weight: 600; font-size: 0.92rem; background: transparent;
}}
.stTabs [aria-selected="true"] {{
    background: linear-gradient(135deg, rgba(56,189,248,0.18), rgba(167,139,250,0.14)) !important;
    color: {C['text']} !important;
}}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* Buttons */
.stButton > button {{
    border-radius: 10px; border: 1px solid {C['border']}; background: {C['panel']};
    color: {C['text']}; font-weight: 600; transition: all .15s ease;
}}
.stButton > button:hover {{ border-color: {C['accent']}; color: {C['accent']}; transform: translateY(-1px); }}
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, #0ea5e9, #6366f1); border: none; color: white;
    box-shadow: 0 6px 20px rgba(14,165,233,0.25);
}}
.stButton > button[kind="primary"]:hover {{ color: white; filter: brightness(1.1); }}

/* Expanders */
div[data-testid="stExpander"] details {{
    background: {C['panel']}; border: 1px solid {C['border']}; border-radius: 12px;
}}
div[data-testid="stExpander"] summary:hover {{ color: {C['accent']}; }}

/* Chat */
div[data-testid="stChatMessage"] {{
    background: {C['panel']}; border: 1px solid {C['border']}; border-radius: 14px; padding: 14px 16px;
}}

/* Cards */
.lp-hero {{
    display:flex; justify-content:space-between; align-items:center; gap:24px; flex-wrap:wrap;
    padding: 18px 22px; border-radius: 14px; margin-bottom: 16px;
    background: linear-gradient(135deg, rgba(17,24,39,0.95), rgba(15,22,38,0.95));
    border: 1px solid {C['border']};
    box-shadow: 0 10px 40px rgba(0,0,0,0.30);
}}
.lp-hero .eyebrow {{ font-size:12px; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:{C['accent']}; }}
.lp-hero h1 {{ margin:4px 0 0; padding:0; font-size: 22px; font-weight: 700; line-height:1.3; color:{C['text']}; }}
.lp-hero .subline {{ margin: 4px 0 0; color: {C['muted']}; font-size: 13px; }}
.lp-foot {{
    display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap; margin-top:40px; padding:16px 2px 0;
    border-top:1px solid {C['border']}; color:{C['muted']}; font-size:12px;
}}
.lp-foot b {{ color:{C['text']}; font-weight:600; }}
.lp-chip {{
    display:inline-flex; align-items:center; gap:8px; padding: 6px 12px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase;
    border: 1px solid; white-space: nowrap;
}}
.lp-dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
.lp-pulse {{ animation: lp-pulse 1.8s infinite; }}
@keyframes lp-pulse {{
    0% {{ box-shadow: 0 0 0 0 currentColor; }}
    70% {{ box-shadow: 0 0 0 8px rgba(0,0,0,0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(0,0,0,0); }}
}}
.lp-kpi {{
    position: relative; overflow:hidden;
    background: linear-gradient(160deg, {C['panel']}, {C['panel2']});
    border: 1px solid {C['border']}; border-radius: 16px; padding: 18px 20px; height: 100%;
    transition: border-color .2s ease, transform .2s ease;
}}
.lp-kpi:hover {{ border-color: rgba(56,189,248,0.5); transform: translateY(-2px); }}
.lp-kpi::before {{
    content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background: var(--kc);
}}
.lp-kpi .lbl {{ color:{C['muted']}; font-size:12px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }}
.lp-kpi .val {{ font-size:28px; font-weight:700; margin-top:6px; color:{C['text']}; line-height:1.2; word-break: break-word; }}
.lp-kpi .val.small {{ font-size:16px; font-weight:600; padding-top:9px; padding-bottom:5px; font-family:'JetBrains Mono', monospace;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis; word-break:normal; }}
.lp-kpi .sub {{ color:{C['muted']}; font-size:12px; margin-top:6px; }}
.lp-section {{ display:flex; align-items:baseline; justify-content:space-between; gap:12px; flex-wrap:wrap; margin: 28px 0 10px; }}
.lp-section h3 {{ margin:0; padding:0; font-size:16px; font-weight:600; color:{C['text']}; }}
.lp-section span {{ color:{C['muted']}; font-size:12px; }}
.lp-card {{
    background: {C['panel']}; border: 1px solid {C['border']}; border-radius: 14px; padding: 16px 18px;
}}
.lp-svc {{
    background: {C['panel']}; border: 1px solid {C['border']}; border-radius: 12px; padding: 12px 14px;
    border-top: 3px solid var(--sc); margin-bottom: 10px;
}}
.lp-svc .name {{ font-family:'JetBrains Mono', monospace; font-size:12.5px; color:{C['text']}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.lp-tag {{ display:inline-block; font-family:'JetBrains Mono', monospace; font-size:11.5px; color:#cbd5e1; background:#0b1220;
    border:1px solid {C['border']}; border-radius:6px; padding:2px 7px; margin:3px 4px 0 0; max-width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.lp-svc .meta {{ display:flex; justify-content:space-between; margin-top:8px; font-size:0.76rem; color:{C['muted']}; }}
.lp-svc .state {{ font-weight:700; color: var(--sc); }}
.lp-banner {{
    border-radius: 12px; padding: 12px 16px; font-size: 0.86rem; margin: 6px 0 12px;
    border: 1px dashed rgba(245,158,11,0.5); background: rgba(245,158,11,0.07); color: #fcd34d;
}}
.lp-banner.info {{ border-color: rgba(56,189,248,0.45); background: rgba(56,189,248,0.06); color: #7dd3fc; }}
.lp-log {{
    font-family:'JetBrains Mono', monospace; font-size:0.78rem; color:#cbd5e1;
    background:#070b13; border:1px solid {C['border']}; border-left:3px solid var(--lc, {C['red']});
    border-radius:8px; padding:8px 12px; margin:6px 0; white-space:pre-wrap; word-break:break-word;
}}
.lp-action {{
    background: linear-gradient(160deg, {C['panel']}, {C['panel2']});
    border: 1px solid {C['border']}; border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;
    display:flex; gap:16px; align-items:flex-start;
}}
.lp-action .rank {{
    flex: 0 0 34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center;
    font-weight:800; background: rgba(56,189,248,0.12); color:{C['accent']}; border:1px solid rgba(56,189,248,0.35);
}}
.lp-action .body {{ flex:1; }}
.lp-action .title {{ font-weight:600; color:{C['text']}; font-size:0.93rem; line-height:1.45; }}
.lp-action .meta {{ display:flex; gap:18px; flex-wrap:wrap; margin-top:10px; font-size:0.78rem; color:{C['muted']}; }}
.lp-bar {{ height:6px; border-radius:999px; background:#1f2937; overflow:hidden; width:140px; display:inline-block; vertical-align:middle; margin-left:6px; }}
.lp-bar > i {{ display:block; height:100%; background: linear-gradient(90deg,#38bdf8,#a78bfa); }}
.lp-why {{
    background: linear-gradient(135deg, rgba(56,189,248,0.08), rgba(167,139,250,0.06));
    border: 1px solid rgba(56,189,248,0.25); border-radius: 14px; padding: 18px 20px; line-height:1.6;
}}
.lp-why .k {{ color:{C['accent']}; font-weight:700; font-size:0.76rem; letter-spacing:.08em; text-transform:uppercase; }}
.lp-src {{ display:flex; align-items:center; justify-content:space-between; font-size:0.8rem; padding:6px 0; color:{C['muted']}; border-bottom:1px solid rgba(30,41,59,0.6); }}
.lp-src b {{ color:{C['text']}; font-weight:500; font-family:'JetBrains Mono', monospace; font-size:0.76rem; }}
.lp-brand {{ display:flex; align-items:center; gap:10px; margin-bottom: 6px; }}
.lp-brand .logo {{
    width:36px; height:36px; border-radius:10px; display:flex; align-items:center; justify-content:center;
    background: linear-gradient(135deg,#0ea5e9,#8b5cf6); font-size:1.1rem; box-shadow:0 6px 18px rgba(14,165,233,0.35);
}}
.lp-brand .t {{ font-weight:800; font-size:1.15rem; color:{C['text']}; }}
.lp-brand .s {{ font-size:0.72rem; color:{C['muted']}; letter-spacing:.05em; text-transform:uppercase; }}
.lp-drv {{ padding:8px 0 8px 14px; border-left:2px solid {C['border']}; margin:4px 0; color:#cbd5e1; font-size:0.86rem; }}
.lp-muted {{ color:{C['muted']}; font-size:13px; }}
.stMarkdown code {{ color:#7dd3fc; background:#0b1220; border:1px solid {C['border']}; border-radius:5px; padding:1px 5px; font-size:12.5px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading (cache keyed on file mtime so a refresh picks up new merges)
# ---------------------------------------------------------------------------
def _mtime(path: str) -> float:
    p = _abs(path)
    return os.path.getmtime(p) if os.path.exists(p) else -1.0


@st.cache_data(show_spinner=False)
def load_json(path: str, _mtime_key: float) -> Optional[Any]:
    p = _abs(path)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_metrics(_mtime_key: float) -> pd.DataFrame:
    p = _abs(METRICS_PATH)
    if not os.path.exists(p):
        return pd.DataFrame(columns=["dataset", "time_bucket", "total_logs", "error_count", "error_rate"])
    df = pd.read_csv(p)
    df["time_bucket"] = pd.to_datetime(df["time_bucket"])
    return df.sort_values(["dataset", "time_bucket"]).reset_index(drop=True)


@st.cache_data(show_spinner="Loading unified logs…")
def load_logs(_mtime_key: float) -> pd.DataFrame:
    p = _abs(UNIFIED_LOGS_PATH)
    if not os.path.exists(p):
        return pd.DataFrame(columns=["log_id", "dataset", "timestamp", "service", "level", "is_error", "label", "raw_message"])
    df = pd.read_csv(p, dtype={"raw_message": str})
    df["raw_message"] = df["raw_message"].fillna("")
    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    df["bucket"] = df["ts"].dt.floor("5min")
    df["_search"] = (df["service"].astype(str) + " " + df["level"].astype(str) + " " + df["raw_message"]).str.lower()
    return df


def load_all() -> Dict[str, Any]:
    return {
        "metrics": load_metrics(_mtime(METRICS_PATH)),
        "logs": load_logs(_mtime(UNIFIED_LOGS_PATH)),
        "anomalies": load_json(ANOMALIES_PATH, _mtime(ANOMALIES_PATH)),
        "predictions": load_json(PREDICTIONS_PATH, _mtime(PREDICTIONS_PATH)),
        "rca": load_json(RCA_GRAPH_PATH, _mtime(RCA_GRAPH_PATH)),
        "advisor": load_json(ADVISOR_REPORT_PATH, _mtime(ADVISOR_REPORT_PATH)),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def esc(value: Any) -> str:
    return html.escape(str(value))


def severity_band(score: float) -> Tuple[str, str]:
    if score >= 80:
        return "CRITICAL", C["red"]
    if score >= 60:
        return "HIGH", "#f97316"
    if score >= 40:
        return "MEDIUM", C["orange"]
    return "LOW", C["yellow"]


def section(title: str, hint: str = "") -> None:
    st.markdown(f'<div class="lp-section"><h3>{esc(title)}</h3><span>{esc(hint)}</span></div>', unsafe_allow_html=True)


def banner(text: str, kind: str = "warn") -> None:
    cls = "lp-banner info" if kind == "info" else "lp-banner"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str, color: str, small: bool = False) -> str:
    vcls = "val small" if small else "val"
    return (
        f'<div class="lp-kpi" style="--kc:{color}"><div class="lbl">{esc(label)}</div>'
        f'<div class="{vcls}" title="{esc(value)}">{esc(value)}</div><div class="sub">{sub}</div></div>'
    )


def base_layout(fig: go.Figure, height: int = 380, **kw: Any) -> go.Figure:
    layout: Dict[str, Any] = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=C["muted"], size=12),
        margin=dict(l=8, r=8, t=36, b=8),
        height=height,
        hoverlabel=dict(bgcolor="#0f172a", bordercolor=C["border"], font=dict(family="Inter", size=12, color=C["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=C["text"])),
    )
    layout.update(kw)
    fig.update_layout(**layout)
    return fig


def dataset_anomalies(data: Dict[str, Any], ds: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Return anomaly records for ``ds`` and whether they came from anomalies.json."""
    raw = data["anomalies"]
    if isinstance(raw, list):
        return [a for a in raw if str(a.get("dataset", "")).lower() == ds], True
    # Fallback: rolling z-score on metrics_5min.csv error_rate.
    m = data["metrics"]
    m = m[m["dataset"] == ds].copy()
    if m.empty:
        return [], False
    base = m["error_rate"].shift(1).rolling(10, min_periods=3)
    z = (m["error_rate"] - base.mean()) / base.std().replace(0, np.nan)
    m["z"] = z.fillna(0)
    out = []
    for i, r in m[(m["z"] >= 3) & (m["error_count"] > 0)].iterrows():
        out.append(
            {
                "anomaly_id": f"fallback_{ds}_{i}",
                "dataset": ds,
                "time_bucket": r["time_bucket"].strftime("%Y-%m-%d %H:%M:%S"),
                "severity_score": float(min(100.0, 40 + r["z"] * 5)),
                "affected_services": [],
                "reason": f"Error rate {r['error_rate']:.2%} with rolling z-score {r['z']:.1f} (metrics fallback).",
                "evidence_logs": [],
            }
        )
    return out, False


def dataset_rca(data: Dict[str, Any], ds: str, logs: pd.DataFrame) -> Tuple[Dict[str, Any], bool]:
    raw = data["rca"]
    if isinstance(raw, dict) and isinstance(raw.get(ds), dict):
        return raw[ds], True
    # Fallback: per-service error counts from unified logs, earliest failing service as suspect.
    errs = logs[logs["is_error"] == 1]
    if errs.empty:
        return {"nodes": [], "edges": [], "root_cause_services": [], "timeline_events": []}, False
    agg = errs.groupby("service").agg(error_count=("log_id", "count"), first=("ts", "min")).sort_values("first")
    root = agg.index[0]
    mx = agg["error_count"].max()
    nodes = [
        {
            "id": s,
            "label": s,
            "error_count": int(r["error_count"]),
            "severity": round(float(r["error_count"] / mx), 4),
            "role": "root_cause" if s == root else "victim",
            "is_root_cause": s == root,
            "first_error_time": str(r["first"]),
        }
        for s, r in agg.iterrows()
    ]
    events = [
        {"timestamp": str(r["ts"]), "service": r["service"], "event": r["raw_message"], "severity": r["level"]}
        for _, r in errs.sort_values("ts").groupby("service").head(3).iterrows()
    ]
    return {"nodes": nodes, "edges": [], "root_cause_services": [root], "timeline_events": events}, False


def node_role(node: Dict[str, Any], g: nx.DiGraph) -> str:
    role = node.get("role")
    if role in ROLE_COLOR:
        return role
    if node.get("is_root_cause"):
        return "root_cause"
    nid = node.get("id")
    if nid in g and g.out_degree(nid) > 0:
        return "propagator"
    if nid in g and g.in_degree(nid) > 0:
        return "victim"
    return "victim" if node.get("error_count", 0) else "service"


def heuristic_advisor(ds_label: str, pred: Optional[Dict[str, Any]], rca: Dict[str, Any],
                      anomalies: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Rule-based stand-in for p4_agents until advisor_report.json is merged."""
    roots = rca.get("root_cause_services") or []
    root = roots[0] if roots else (anomalies[0]["affected_services"][0] if anomalies and anomalies[0]["affected_services"] else "unknown")
    nodes = {n["id"]: n for n in rca.get("nodes", [])}
    props = [n["id"] for n in rca.get("nodes", []) if n.get("role") == "propagator"]
    victims = [n["id"] for n in rca.get("nodes", []) if n.get("role") == "victim"]
    prob = float(pred.get("failure_probability", 0.0)) if pred else 0.0
    risk = pred.get("risk_level", "UNKNOWN") if pred else "UNKNOWN"
    top = max(anomalies, key=lambda a: a["severity_score"]) if anomalies else None
    first_evt = next((e for e in rca.get("timeline_events", []) if e.get("service") == root), None)

    why = [f"<b>{esc(root)}</b> is the earliest failing service"]
    if root in nodes and nodes[root].get("first_error_time"):
        why[-1] += f" (first error at {esc(str(nodes[root]['first_error_time'])[:19])})"
    why[-1] += f" and carries {nodes.get(root, {}).get('error_count', 'most')} error events."
    if props:
        why.append(f"Its failures fan out through {len(props)} propagator service(s): {esc(', '.join(props[:4]))}.")
    if victims:
        why.append(f"Downstream victims showing secondary errors: {esc(', '.join(victims[:4]))}.")
    if top:
        why.append(f"The sharpest anomaly window ({esc(top['time_bucket'])}) scored {top['severity_score']:.1f}/100. {esc(top['reason'])}")
    if pred and pred.get("drivers"):
        why.append(f"Forecast: {esc(pred['drivers'][0])}")

    snippet = (first_evt or {}).get("event") or (top["evidence_logs"][0] if top and top["evidence_logs"] else "")
    conf = round(min(0.95, 0.55 + prob * 0.4 + (0.1 if rca.get("edges") else 0)), 2)
    actions = [
        {
            "action": f"Isolate and inspect {root}: start from its first failing event"
            + (f" — “{snippet[:110]}”" if snippet else "."),
            "confidence": conf,
            "expected_recovery": "15–30 min",
            "priority": "P1",
        }
    ]
    if props:
        actions.append(
            {
                "action": f"Rate-limit or drain traffic through {', '.join(props[:3])} to stop failure propagation while {root} is remediated.",
                "confidence": round(conf - 0.08, 2),
                "expected_recovery": "5–10 min",
                "priority": "P1",
            }
        )
    if victims:
        actions.append(
            {
                "action": f"Verify {', '.join(victims[:3])} recover once the root cause is fixed; restart only if errors persist for 2+ windows.",
                "confidence": round(conf - 0.15, 2),
                "expected_recovery": "10–20 min",
                "priority": "P2",
            }
        )
    actions.append(
        {
            "action": f"Add an early-warning alert on 5-min error_rate z-score ≥ 3 for {ds_label} so on-call is paged at the first surge, not after the outage.",
            "confidence": 0.7,
            "expected_recovery": "Preventive",
            "priority": "P3",
        }
    )
    summary = f"{ds_label} is at {risk} risk ({prob * 100:.1f}% failure probability) with {len(anomalies)} anomaly window(s); suspected root cause {root}."
    return {"summary": summary, "why_happening": " ".join(why), "recommended_actions": actions, "confidence": conf}


def normalize_actions(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for i, a in enumerate(report.get("recommended_actions") or []):
        if isinstance(a, dict):
            out.append(
                {
                    "action": a.get("action") or a.get("title") or a.get("description") or str(a),
                    "confidence": float(a.get("confidence", report.get("confidence", 0.0)) or 0.0),
                    "expected_recovery": a.get("expected_recovery") or a.get("eta") or "—",
                    "priority": a.get("priority") or f"P{min(i + 1, 3)}",
                }
            )
        else:
            out.append(
                {
                    "action": str(a),
                    "confidence": float(report.get("confidence", 0.0) or 0.0),
                    "expected_recovery": "—",
                    "priority": f"P{min(i + 1, 3)}",
                }
            )
    return out


# ---------------------------------------------------------------------------
# Natural-language Q&A fallback
# ---------------------------------------------------------------------------
STOPWORDS = set(
    "a an the is are was were be been of to in on for with and or what whats what's which who why how when where "
    "my your our their this that these those it its me show tell give find any all there do does did can could "
    "logs log much many time until service services please about from at by".split()
)


def fallback_answer(question: str, ds: str, ds_label: str, data: Dict[str, Any], logs: pd.DataFrame,
                    anomalies: List[Dict[str, Any]], rca: Dict[str, Any]) -> Tuple[str, Optional[pd.DataFrame]]:
    q = question.lower().strip()
    pred = (data["predictions"] or {}).get(ds)

    if "root cause" in q or "root-cause" in q or "culprit" in q:
        roots = rca.get("root_cause_services") or []
        if not roots:
            return f"I couldn't identify a root cause for **{ds_label}** — no error events were found.", None
        nodes = {n["id"]: n for n in rca.get("nodes", [])}
        r = roots[0]
        n = nodes.get(r, {})
        lines = [f"**{r}** is the most likely root cause in {ds_label}."]
        if n.get("first_error_time"):
            lines.append(f"- It failed first, at `{str(n['first_error_time'])[:23]}`.")
        if n.get("error_count") is not None:
            lines.append(f"- It produced **{n['error_count']:,}** error events.")
        outs = sorted((e for e in rca.get("edges", []) if e.get("source") == r), key=lambda e: -float(e.get("weight", 0)))
        if outs:
            lines.append("- Propagates to: " + ", ".join(f"`{e['target']}` (~{e.get('avg_lag_sec', 0):.0f}s lag)" for e in outs[:4]))
        svc_logs = logs[logs["service"] == r]
        flagged = svc_logs[(svc_logs["is_error"] == 1) | (svc_logs["label"] == 1)]
        ev = (flagged if not flagged.empty else svc_logs).sort_values("ts").head(8)
        return "\n".join(lines), ev[["timestamp", "service", "level", "raw_message"]] if not ev.empty else None

    if any(k in q for k in ("time until", "time to failure", "ttf", "how long", "when will", "fail")):
        if not pred:
            return "predictions.json isn't merged yet, so I can't forecast time-to-failure.", None
        ttf = pred.get("time_to_failure_minutes")
        head = (
            f"**~{ttf:.0f} minutes** until projected failure." if ttf is not None
            else "**No failure is currently projected** — the error trajectory isn't climbing toward critical thresholds."
        )
        body = [
            head,
            f"- Risk level: **{pred.get('risk_level')}** · failure probability **{pred.get('failure_probability', 0) * 100:.1f}%**",
            f"- Trend slope: `{pred.get('trend_slope')}` per 5-min bucket",
        ]
        body += [f"- {d}" for d in pred.get("drivers", [])]
        return "\n".join(body), None

    if "what's with" in q or "whats with" in q or "summary" in q or "overview" in q or "status" in q or "health" in q:
        m = data["metrics"]
        m = m[m["dataset"] == ds]
        total = int(m["total_logs"].sum()) if not m.empty else len(logs)
        errors = int(m["error_count"].sum()) if not m.empty else int(logs["is_error"].sum())
        top = logs[logs["is_error"] == 1]["service"].value_counts().head(3)
        lines = [
            f"Here's the state of **{ds_label}** logs:",
            f"- **{total:,}** logs across **{len(m)}** five-minute windows, **{errors:,}** errors ({(errors / total * 100) if total else 0:.2f}%).",
            f"- **{len(anomalies)}** anomaly window(s) detected"
            + (f"; worst at `{max(anomalies, key=lambda a: a['severity_score'])['time_bucket']}` "
               f"(severity {max(a['severity_score'] for a in anomalies):.1f})." if anomalies else "."),
        ]
        if not top.empty:
            lines.append("- Noisiest error sources: " + ", ".join(f"`{s}` ({c:,})" for s, c in top.items()))
        if rca.get("root_cause_services"):
            lines.append(f"- Suspected root cause: **{rca['root_cause_services'][0]}**")
        if pred:
            lines.append(f"- Forecast risk: **{pred.get('risk_level')}** ({pred.get('failure_probability', 0) * 100:.1f}% failure probability)")
        sample = logs[logs["is_error"] == 1].sort_values("ts", ascending=False).head(8)
        return "\n".join(lines), sample[["timestamp", "service", "level", "raw_message"]] if not sample.empty else None

    terms = [t for t in re.findall(r"[a-z0-9_.\-/]+", q) if t not in STOPWORDS and len(t) > 2]
    if not terms:
        return "Try asking about a service, an error keyword (e.g. *timeout*, *ciod*, *instance*), the root cause, or time to failure.", None
    hits = np.zeros(len(logs), dtype=int)
    for t in terms:
        hits += logs["_search"].str.contains(re.escape(t), regex=True).to_numpy().astype(int)
    res = logs.assign(_hits=hits)
    res = res[res["_hits"] > 0]
    if res.empty:
        return f"No {ds_label} log lines matched {', '.join(f'`{t}`' for t in terms)}.", None
    res = res.sort_values(["_hits", "is_error", "ts"], ascending=[False, False, True])
    by_svc = res["service"].value_counts().head(3)
    lines = [
        f"Found **{len(res):,}** {ds_label} log lines matching {', '.join(f'`{t}`' for t in terms)}"
        f" — **{int(res['is_error'].sum()):,}** of them are errors.",
        "- Top services: " + ", ".join(f"`{s}` ({c:,})" for s, c in by_svc.items()),
        f"- Spanning `{str(res['ts'].min())[:19]}` → `{str(res['ts'].max())[:19]}`",
    ]
    return "\n".join(lines), res.head(25)[["timestamp", "service", "level", "raw_message"]]


def ask(question: str, ds: str, ds_label: str, data: Dict[str, Any], logs: pd.DataFrame,
        anomalies: List[Dict[str, Any]], rca: Dict[str, Any]) -> Dict[str, Any]:
    if p4_agents is not None and hasattr(p4_agents, "ask_logs"):
        try:
            res = p4_agents.ask_logs(question, ds)
            text = res.get("answer") if isinstance(res, dict) else str(res)
            return {"role": "assistant", "content": text or "(empty response)", "source": "p4_agents · LangGraph"}
        except Exception as exc:  # fall through to local search
            note = f"p4_agents.ask_logs failed ({exc}); answered locally."
        else:
            note = ""
    else:
        note = ""
    text, df = fallback_answer(question, ds, ds_label, data, logs, anomalies, rca)
    return {
        "role": "assistant",
        "content": text,
        "table": df.to_dict("records") if df is not None else None,
        "source": note or "Local pandas search over unified_logs.csv",
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
data = load_all()

with st.sidebar:
    st.markdown(
        '<div class="lp-brand"><div class="logo">⚡</div><div><div class="t">LogPulse</div>'
        '<div class="s">Predictive Incident Intelligence</div></div></div>',
        unsafe_allow_html=True,
    )
    st.divider()
    ds_label = st.segmented_control("Dataset", list(DATASETS), default="OpenStack", key="ds_label") or "OpenStack"
    ds = DATASETS[ds_label]
    min_sev = st.slider("Minimum anomaly severity", 0, 100, 0, step=5,
                        help="Hide anomaly windows below this 0–100 severity score.")
    st.caption("Bands: Low < 40 · Medium 40–60 · High 60–80 · Critical ≥ 80")

    run_label = "Run Multi-Agent Pipeline" if p4_agents is not None and hasattr(p4_agents, "run_incident_pipeline") else "Refresh pipeline outputs"
    if st.button("▶  Run Multi-Agent Pipeline", type="primary", width="stretch", help=run_label):
        if p4_agents is not None and hasattr(p4_agents, "run_incident_pipeline"):
            with st.spinner(f"Running LangGraph agents on {ds_label}…"):
                try:
                    p4_agents.run_incident_pipeline(ds)
                    st.session_state["_pipeline_msg"] = ("ok", f"Multi-agent pipeline finished for {ds_label}.")
                except Exception as exc:
                    st.session_state["_pipeline_msg"] = ("err", f"Pipeline failed: {exc}")
        else:
            st.session_state["_pipeline_msg"] = ("info", "p4_agents not merged yet — reloaded the latest JSON outputs.")
        st.cache_data.clear()
        st.rerun()

    if "_pipeline_msg" in st.session_state:
        kind, msg = st.session_state.pop("_pipeline_msg")
        st.toast(msg, icon="✅" if kind == "ok" else ("⚠️" if kind == "err" else "🔄"))

    st.markdown(f'<div style="margin:22px 0 4px;font-size:12px;font-weight:600;letter-spacing:.06em;'
                f'text-transform:uppercase;color:{C["muted"]}">Pipeline sources</div>', unsafe_allow_html=True)
    sources = [
        ("P1 · metrics_5min.csv", METRICS_PATH),
        ("P1 · unified_logs.csv", UNIFIED_LOGS_PATH),
        ("P2 · anomalies.json", ANOMALIES_PATH),
        ("P2 · predictions.json", PREDICTIONS_PATH),
        ("P3 · rca_graph.json", RCA_GRAPH_PATH),
        ("P4 · advisor_report.json", ADVISOR_REPORT_PATH),
    ]
    rows = []
    for name, path in sources:
        ok = os.path.exists(_abs(path))
        color = C["green"] if ok else C["orange"]
        state = "live" if ok else "fallback"
        rows.append(
            f'<div class="lp-src"><b>{esc(name)}</b><span style="color:{color};font-weight:600">'
            f'<span class="lp-dot" style="background:{color};margin-right:6px"></span>{state}</span></div>'
        )
    agent_ok = p4_agents is not None and hasattr(p4_agents, "ask_logs")
    rows.append(
        f'<div class="lp-src"><b>P4 · p4_agents module</b><span style="color:{C["green"] if agent_ok else C["orange"]};font-weight:600">'
        f'<span class="lp-dot" style="background:{C["green"] if agent_ok else C["orange"]};margin-right:6px"></span>'
        f'{"live" if agent_ok else "fallback"}</span></div>'
    )
    st.markdown("".join(rows), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Per-dataset views
# ---------------------------------------------------------------------------
metrics = data["metrics"][data["metrics"]["dataset"] == ds].copy()
logs_all = data["logs"]
logs = logs_all[logs_all["dataset"] == ds]
anoms_all, anoms_live = dataset_anomalies(data, ds)
anoms = sorted([a for a in anoms_all if a["severity_score"] >= min_sev], key=lambda a: -a["severity_score"])
rca, rca_live = dataset_rca(data, ds, logs)
pred = (data["predictions"] or {}).get(ds) if isinstance(data["predictions"], dict) else None

risk = (pred or {}).get("risk_level", "UNKNOWN")
risk_c = RISK_COLOR.get(risk, C["muted"])
span = ""
if not metrics.empty:
    span = f"{metrics['time_bucket'].min():%d %b %Y %H:%M} → {metrics['time_bucket'].max():%d %b %Y %H:%M}"

n_live = sum(os.path.exists(_abs(p)) for _, p in sources)
st.markdown(
    f"""
<div class="lp-hero">
  <div>
    <div class="eyebrow">Predictive incident intelligence</div>
    <h1>{esc(ds_label)} incident overview</h1>
    <div class="subline">{esc(span)} &nbsp;·&nbsp; {len(logs):,} log lines &nbsp;·&nbsp; {logs["service"].nunique()} services</div>
  </div>
  <div style="display:flex;gap:8px;flex-wrap:wrap">
    <span class="lp-chip" style="color:{risk_c};border-color:{risk_c}55;background:{risk_c}14">
      <span class="lp-dot lp-pulse" style="background:{risk_c};color:{risk_c}"></span>{esc(risk)} risk</span>
    <span class="lp-chip" style="color:{C['violet']};border-color:{C['violet']}55;background:{C['violet']}12">
      {len(anoms_all)} anomaly windows</span>
    <span class="lp-chip" style="color:{C['accent']};border-color:{C['accent']}55;background:{C['accent']}12">
      {n_live}/{len(sources)} sources live</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    ["Day 1 · Log explorer & early detection", "Day 2 · Prediction, root cause & remediation", "Ask your logs"]
)

# ---------------------------------------------------------------------------
# Tab 1
# ---------------------------------------------------------------------------
with tab1:
    total_logs = int(metrics["total_logs"].sum()) if not metrics.empty else len(logs)
    total_err = int(metrics["error_count"].sum()) if not metrics.empty else int(logs["is_error"].sum())
    err_rate = (total_err / total_logs * 100) if total_logs else 0.0
    peak_rate = float(metrics["error_rate"].max() * 100) if not metrics.empty else 0.0
    roots = rca.get("root_cause_services") or []
    if roots:
        at_risk, at_src = roots[0], "RCA graph root cause" if rca_live else "earliest failing service"
    elif anoms_all and anoms_all[0]["affected_services"]:
        at_risk, at_src = pd.Series([s for a in anoms_all for s in a["affected_services"]]).mode()[0], "most-affected service"
    else:
        at_risk, at_src = "—", "no errors observed"

    cols = st.columns(4)
    cards = [
        kpi("Total logs", f"{total_logs:,}", f"{len(metrics)} five-minute windows", C["accent"]),
        kpi("Error rate", f"{err_rate:.2f}%", f"{total_err:,} errors · peak {peak_rate:.1f}%",
            C["red"] if err_rate > 5 else (C["orange"] if err_rate > 0.5 else C["green"])),
        kpi("Detected anomalies", f"{len(anoms)}", f"of {len(anoms_all)} · severity ≥ {min_sev}"
            + ("" if anoms_live else " · <span style='color:#fcd34d'>metrics fallback</span>"), C["violet"]),
        kpi("Primary at-risk service", at_risk, esc(at_src), C["orange"], small=True),
    ]
    for col, card in zip(cols, cards):
        col.markdown(card, unsafe_allow_html=True)

    section("Traffic vs. error rate", "Hover for detail · drag to zoom · double-click to reset")
    if not anoms_live:
        banner("<b>anomalies.json</b> isn't merged yet — red markers below come from a rolling z-score on "
               "<code>metrics_5min.csv</code>.")
    if metrics.empty:
        banner("metrics_5min.csv is missing — run <code>python p1_data/ingest.py</code> first.")
    else:
        mb = metrics.copy()
        mb["bucket_s"] = mb["time_bucket"].dt.strftime("%Y-%m-%d %H:%M:%S")
        # Buckets are sparse (days-long gaps), so plot them as evenly spaced categories.
        mb["xl"] = mb["time_bucket"].dt.strftime("%d %b %H:%M")
        label_to_bucket = dict(zip(mb["xl"], mb["time_bucket"]))
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=mb["xl"], y=mb["total_logs"], name="Total logs",
            marker=dict(color="rgba(56,189,248,0.35)", line=dict(color="rgba(56,189,248,0.7)", width=0.5)),
            customdata=np.stack([mb["bucket_s"], mb["error_count"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>Logs: %{y:,}<br>Errors: %{customdata[1]:,}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=mb["xl"], y=mb["error_rate"] * 100, name="Error rate %", yaxis="y2", mode="lines",
            line=dict(color=C["orange"], width=2, shape="linear"),
            fill="tozeroy", fillcolor="rgba(245,158,11,0.08)",
            hovertemplate="%{x}<br>Error rate: %{y:.2f}%<extra></extra>",
        ))
        if anoms:
            ad = pd.DataFrame(anoms)
            ad["t"] = pd.to_datetime(ad["time_bucket"])
            ad = ad.merge(mb[["time_bucket", "error_rate", "xl"]], left_on="t", right_on="time_bucket", how="inner")
            ad["y"] = ad["error_rate"].fillna(0) * 100
            ad["svc"] = ad["affected_services"].apply(lambda s: ", ".join(s) or "—")
            fig.add_trace(go.Scatter(
                x=ad["xl"], y=ad["y"], name="Anomaly", yaxis="y2", mode="markers",
                marker=dict(symbol="diamond", size=ad["severity_score"] / 100 * 12 + 9, color=C["red"],
                            line=dict(color="white", width=1.2)),
                customdata=np.stack([ad["severity_score"], ad["svc"], ad["anomaly_id"]], axis=-1),
                hovertemplate="<b>⚠ %{customdata[2]}</b><br>%{x}<br>Severity: %{customdata[0]:.1f}/100"
                              "<br>Services: %{customdata[1]}<extra></extra>",
            ))
        base_layout(
            fig, height=420, bargap=0.15, dragmode="zoom", clickmode="event+select",
            xaxis=dict(type="category", showgrid=False, linecolor=C["border"], tickangle=0,
                       tickvals=list(mb["xl"].iloc[::max(1, len(mb) // 7)]), tickfont=dict(size=11),
                       rangeslider=dict(visible=True, thickness=0.07, bgcolor="#0f1626")),
            yaxis=dict(title="Logs / 5 min", gridcolor="rgba(148,163,184,0.08)", zeroline=False),
            yaxis2=dict(title="Error rate %", overlaying="y", side="right", showgrid=False, zeroline=False,
                        rangemode="tozero"),
        )
        ev = st.plotly_chart(fig, width="stretch", key=f"timeline_{ds}", on_select="rerun", selection_mode="points",
                             config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})

        picked = None
        try:
            pts = ev.selection.points if ev else []
            if pts:
                picked = label_to_bucket.get(pts[0].get("x"))
        except Exception:
            picked = None

        # Window picker: anomaly windows first, then the rest. A chart click overrides it.
        anom_ts = {pd.to_datetime(a["time_bucket"]): a for a in anoms_all}
        opts = sorted(anom_ts, key=lambda t: -anom_ts[t]["severity_score"]) +             [t for t in mb.sort_values("error_count", ascending=False)["time_bucket"] if t not in anom_ts]

        def _fmt(t: pd.Timestamp) -> str:
            if t in anom_ts:
                return f"⚠ {t:%d %b %Y %H:%M} · anomaly · severity {anom_ts[t]['severity_score']:.1f}"
            n = int(mb.loc[mb["time_bucket"] == t, "error_count"].iloc[0])
            return f"{t:%d %b %Y %H:%M} · {n} errors"

        pc1, pc2 = st.columns([2, 3])
        with pc1:
            chosen = st.selectbox("Inspect a 5-minute window", opts, format_func=_fmt, key=f"win_{ds}")
        with pc2:
            st.markdown('<div class="lp-muted" style="padding-top:34px">Pick a window here, or click a bar on the chart, '
                        'to see the raw logs behind it.</div>', unsafe_allow_html=True)
        picked = picked if picked is not None else chosen
        if picked is not None:
            win = logs[logs["bucket"] == picked]
            c1, c2 = st.columns([1, 2.4])
            with c1:
                st.markdown(
                    f'<div class="lp-card"><div class="lp-muted">Window drill-down</div>'
                    f'<div style="font-size:18px;font-weight:700;margin:6px 0;color:{C["text"]}">{picked:%Y-%m-%d %H:%M}</div>'
                    f'<div class="lp-muted">{len(win):,} logs · {int(win["is_error"].sum()):,} errors · '
                    f'{win["service"].nunique()} services</div><div class="lp-muted" style="margin-top:6px">'
                    f'<span class="lp-dot" style="background:{C["red"]}"></span> errors &nbsp;'
                    f'<span class="lp-dot" style="background:rgba(56,189,248,0.6)"></span> ok · top services</div></div>',
                    unsafe_allow_html=True,
                )
                if not win.empty:
                    sv = win.groupby("service")["is_error"].agg(["count", "sum"]).sort_values(["sum", "count"]).tail(6)
                    sv.index = [i if len(i) <= 22 else "…" + i[-21:] for i in sv.index]
                    f2 = go.Figure()
                    f2.add_trace(go.Bar(y=sv.index, x=sv["count"] - sv["sum"], orientation="h", name="ok",
                                        marker_color="rgba(56,189,248,0.45)", hovertemplate="%{y}<br>%{x} ok<extra></extra>"))
                    f2.add_trace(go.Bar(y=sv.index, x=sv["sum"], orientation="h", name="errors",
                                        marker_color=C["red"], hovertemplate="%{y}<br>%{x} errors<extra></extra>"))
                    st.plotly_chart(base_layout(f2, height=230, barmode="stack", showlegend=False, margin=dict(l=8, r=8, t=10, b=8),
                                                yaxis=dict(tickfont=dict(size=10, family="JetBrains Mono")),
                                                xaxis=dict(gridcolor="rgba(148,163,184,0.08)")),
                                    width="stretch", config={"displayModeBar": False})
            with c2:
                show = win.sort_values(["is_error", "ts"], ascending=[False, True]).head(200)
                st.dataframe(show[["timestamp", "service", "level", "raw_message"]], width="stretch", height=300,
                             hide_index=True)

    section("Early warning signals", f"{len(anoms)} window(s) at severity ≥ {min_sev}, most severe first")
    if not anoms:
        banner("No anomaly windows at this severity threshold. Lower the slider in the sidebar to see more.", "info")
    for a in anoms:
        band, bc = severity_band(a["severity_score"])
        svcs = ", ".join(a.get("affected_services") or []) or "—"
        with st.expander(f"{band} · {a['time_bucket']} · {svcs} · severity {a['severity_score']:.1f}"):
            c1, c2, c3 = st.columns([1, 1, 2])
            c1.markdown(kpi("Severity", f"{a['severity_score']:.1f}", band, bc), unsafe_allow_html=True)
            c2.markdown(kpi("Window", pd.to_datetime(a["time_bucket"]).strftime("%H:%M"),
                            pd.to_datetime(a["time_bucket"]).strftime("%d %b %Y"), C["accent"]), unsafe_allow_html=True)
            c3.markdown(kpi("Affected services", svcs, esc(a.get("anomaly_id", "")), C["orange"], small=True),
                        unsafe_allow_html=True)
            st.markdown(f'<div class="lp-muted" style="margin:12px 0 4px">{esc(a.get("reason", ""))}</div>',
                        unsafe_allow_html=True)
            logs_html = "".join(f'<div class="lp-log">{esc(l)}</div>' for l in a.get("evidence_logs") or [])
            st.markdown(logs_html or '<div class="lp-muted">No evidence snippets attached.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tab 2
# ---------------------------------------------------------------------------
with tab2:
    section("Service health", "Red = root cause / severe · Yellow = erroring · Green = healthy")
    g = nx.DiGraph()
    for n in rca.get("nodes", []):
        g.add_node(n["id"])
    for e in rca.get("edges", []):
        g.add_edge(e["source"], e["target"])
    node_map = {n["id"]: n for n in rca.get("nodes", [])}
    services = sorted(set(logs["service"].dropna().unique()) | set(node_map))
    err_counts = logs[logs["is_error"] == 1]["service"].value_counts()

    def health(svc: str) -> Tuple[str, str, int]:
        n = node_map.get(svc, {})
        ec = int(n.get("error_count", err_counts.get(svc, 0)) or 0)
        if n.get("is_root_cause") or n.get("role") == "root_cause" or float(n.get("severity", 0)) >= 0.5:
            return "CRITICAL", C["red"], ec
        if ec > 0:
            return "DEGRADED", C["yellow"], ec
        return "HEALTHY", C["green"], ec

    hs = sorted(((s, *health(s)) for s in services), key=lambda x: ({"CRITICAL": 0, "DEGRADED": 1, "HEALTHY": 2}[x[1]], -x[3]))
    ncol = 4
    for i in range(0, len(hs), ncol):
        cs = st.columns(ncol)
        for col, (svc, state, colr, ec) in zip(cs, hs[i:i + ncol]):
            role = ROLE_LABEL.get(node_map.get(svc, {}).get("role", ""), "")
            col.markdown(
                f'<div class="lp-svc" style="--sc:{colr}"><div class="name" title="{esc(svc)}">{esc(svc)}</div>'
                f'<div class="meta"><span class="state">● {state}</span><span>{ec:,} errors{(" · " + role) if role else ""}</span></div></div>',
                unsafe_allow_html=True,
            )

    section("Failure forecast", "From predictions.json (P2 predictor)")
    if not pred:
        banner("<b>predictions.json</b> isn't merged yet. Showing the latest observed error rate from "
               "<code>metrics_5min.csv</code> instead of a forecast.")
        last = metrics.tail(12)
        prob = float(min(1.0, last["error_rate"].mean() * 10)) if not last.empty else 0.0
        ttf = None
        drivers = ["Fallback estimate: 10× trailing 12-bucket mean error rate (no trend model)."]
    else:
        prob = float(pred.get("failure_probability", 0.0))
        ttf = pred.get("time_to_failure_minutes")
        drivers = pred.get("drivers", [])
    gc1, gc2, gc3 = st.columns([1.25, 1, 1.6])
    with gc1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            number=dict(suffix="%", font=dict(size=40, color=C["text"])),
            title=dict(text="Failure probability", font=dict(size=13, color=C["muted"])),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=C["muted"], tickfont=dict(size=10)),
                bar=dict(color=risk_c, thickness=0.28), bgcolor="rgba(0,0,0,0)", borderwidth=0,
                steps=[dict(range=[0, 25], color="rgba(34,197,94,0.15)"), dict(range=[25, 50], color="rgba(234,179,8,0.15)"),
                       dict(range=[50, 75], color="rgba(249,115,22,0.15)"), dict(range=[75, 100], color="rgba(239,68,68,0.18)")],
            ),
        ))
        st.plotly_chart(base_layout(gauge, height=250, margin=dict(l=20, r=20, t=40, b=0)), width="stretch",
                        config={"displayModeBar": False})
    with gc2:
        ttf_val = f"{ttf:.0f} min" if isinstance(ttf, (int, float)) else "Not projected"
        ttf_sub = ("Projected until error trajectory crosses critical threshold" if isinstance(ttf, (int, float))
                   else "Trajectory is stable or decelerating — no countdown")
        st.markdown(kpi("Time to failure", ttf_val, ttf_sub, risk_c, small=not isinstance(ttf, (int, float))),
                    unsafe_allow_html=True)
        st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
        slope = (pred or {}).get("trend_slope")
        st.markdown(kpi("Risk level", risk, f"trend slope {slope:+.6f}/bucket" if isinstance(slope, (int, float)) else "no trend model",
                        risk_c), unsafe_allow_html=True)
    with gc3:
        st.markdown('<div class="lp-card" style="height:100%"><div class="lp-muted" style="margin-bottom:6px">Risk drivers</div>'
                    + "".join(f'<div class="lp-drv">{esc(d)}</div>' for d in drivers) + "</div>", unsafe_allow_html=True)

    section("Root cause evidence graph", "Hover a node or edge midpoint for lag & evidence · pick a service to inspect")
    if not rca_live:
        banner("<b>rca_graph.json</b> isn't merged yet — nodes below are derived from per-service error counts in "
               "<code>unified_logs.csv</code> (earliest failing service marked as suspect, no propagation edges).")
    nodes = rca.get("nodes", [])
    if not nodes:
        banner("No erroring services to graph for this dataset.", "info")
    else:
        order = ["root_cause", "propagator", "victim", "service"]
        roles = {n["id"]: node_role(n, g) for n in nodes}
        cols_by_role: Dict[str, List[str]] = {r: [] for r in order}
        for n in sorted(nodes, key=lambda n: str(n.get("first_error_time", ""))):
            cols_by_role[roles[n["id"]]].append(n["id"])
        used = [r for r in order if cols_by_role[r]]
        pos: Dict[str, Tuple[float, float]] = {}
        for xi, r in enumerate(used):
            ids = cols_by_role[r]
            for yi, nid in enumerate(ids):
                y = (len(ids) - 1) / 2 - yi
                pos[nid] = (float(xi) * 1.15, y * 1.25)

        fig = go.Figure()
        annotations = []
        mid_x, mid_y, mid_txt = [], [], []
        maxw = max([float(e.get("weight", 1)) for e in rca.get("edges", [])] or [1])
        for e in rca.get("edges", []):
            if e["source"] not in pos or e["target"] not in pos:
                continue
            (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
            dx, dy = x1 - x0, y1 - y0
            length = max(np.hypot(dx, dy), 1e-6)
            bend = 0.32 if abs(dx) < 1e-6 else 0.10
            cx, cy = (x0 + x1) / 2 - dy / length * bend * length, (y0 + y1) / 2 + dx / length * bend * length
            t = np.linspace(0, 1, 30)
            bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
            by = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
            w = float(e.get("weight", 1))
            width = 1 + 4 * w / maxw
            src_role = roles.get(e["source"], "service")
            fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=ROLE_COLOR[src_role], width=width), opacity=0.35))
            annotations.append(dict(x=bx[-4], y=by[-4], ax=bx[-7], ay=by[-7], xref="x", yref="y", axref="x", ayref="y",
                                    showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=max(1.2, width * 0.6),
                                    arrowcolor=ROLE_COLOR[src_role], opacity=0.85, text=""))
            mid_x.append(bx[15])
            mid_y.append(by[15])
            ev_txt = esc(str(e.get("evidence_snippet", "") or "")[:220])
            ev_txt = "<br>".join(ev_txt[i:i + 80] for i in range(0, len(ev_txt), 80))
            lag = e.get("avg_lag_sec")
            mid_txt.append(
                f"<b>{esc(e['source'])} → {esc(e['target'])}</b><br>{esc(e.get('relation', 'propagates_to'))} · weight {w:g}"
                + (f"<br>avg lag {float(lag):.1f}s" if lag is not None else "")
                + (f"<br><span style='color:#94a3b8'>{ev_txt}</span>" if ev_txt else "")
            )
        if mid_x:
            fig.add_trace(go.Scatter(x=mid_x, y=mid_y, mode="markers", showlegend=False,
                                     marker=dict(size=7, color="#0f172a", line=dict(color="rgba(148,163,184,0.7)", width=1)),
                                     hovertext=mid_txt, hoverinfo="text"))

        maxe = max([n.get("error_count", 0) for n in nodes] or [1]) or 1
        for r in used:
            ids = cols_by_role[r]
            ns = [node_map.get(i) or next(n for n in nodes if n["id"] == i) for i in ids]
            fig.add_trace(go.Scatter(
                x=[pos[i][0] for i in ids], y=[pos[i][1] for i in ids], mode="markers", name=ROLE_LABEL[r],
                marker=dict(size=[22 + 34 * np.sqrt(n.get("error_count", 0) / maxe) for n in ns], color=ROLE_COLOR[r],
                            line=dict(color="rgba(255,255,255,0.85)", width=2), opacity=0.95),
                customdata=ids,
                hovertext=[
                    f"<b>{esc(n['id'])}</b><br>{ROLE_LABEL[r]}<br>errors: {n.get('error_count', 0):,}"
                    f"<br>severity: {float(n.get('severity', 0)):.2f}<br>first error: {esc(str(n.get('first_error_time', '—'))[:23])}"
                    f"<br>out → {g.out_degree(n['id']) if n['id'] in g else 0} · in ← {g.in_degree(n['id']) if n['id'] in g else 0}"
                    for n in ns
                ],
                hoverinfo="text",
            ))
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        base_layout(fig, height=max(400, 125 * max(len(v) for v in cols_by_role.values()) + 120),
                    annotations=annotations, dragmode="pan",
                    xaxis=dict(visible=False, range=[min(xs) - 0.6, max(xs) + 0.6]),
                    yaxis=dict(visible=False, range=[min(ys) - 0.9, max(ys) + 0.7]))
        # Column headers, then node labels as boxed annotations so they stay legible over edges.
        for xi, r in enumerate(used):
            fig.add_annotation(x=xi * 1.15, y=max(ys) + 0.62, text=f"<b>{ROLE_LABEL[r].upper()}</b>", showarrow=False,
                               font=dict(size=11, color=ROLE_COLOR[r]))
        for nid, (x, y) in pos.items():
            short = nid if len(nid) <= 30 else "…" + nid[-29:]
            fig.add_annotation(x=x, y=y, yshift=-34, text=short, showarrow=False,
                               font=dict(size=11, color=C["text"], family="JetBrains Mono, monospace"),
                               bgcolor="rgba(10,14,23,0.88)", bordercolor=C["border"], borderwidth=1, borderpad=3)

        gcol, dcol = st.columns([2.3, 1])
        with gcol:
            if not rca.get("edges"):
                st.markdown('<div class="lp-muted">No propagation edges were detected for this dataset — '
                            'the services below failed independently, earliest failure marked as root cause.</div>',
                            unsafe_allow_html=True)
            gev = st.plotly_chart(fig, width="stretch", key=f"rca_{ds}", on_select="rerun", selection_mode="points",
                                  config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
        sel = None
        try:
            for p in (gev.selection.points if gev else []):
                if isinstance(p.get("customdata"), str) and p["customdata"] in node_map:
                    sel = p["customdata"]
                    break
        except Exception:
            sel = None
        default_sel = (rca.get("root_cause_services") or [nodes[0]["id"]])[0]
        node_ids = [default_sel] + [n["id"] for n in nodes if n["id"] != default_sel]
        with dcol:
            pick = st.selectbox("Inspect service", node_ids, key=f"node_{ds}",
                                format_func=lambda i: f"{ROLE_LABEL[roles.get(i, 'service')]} · {i}")
        sel = sel or pick
        n = node_map.get(sel, {})
        r = roles.get(sel, "service")
        with dcol:
            ins = [e for e in rca.get("edges", []) if e["target"] == sel]
            outs = [e for e in rca.get("edges", []) if e["source"] == sel]
            evs = [e for e in rca.get("timeline_events", []) if e.get("service") == sel][:4]
            st.markdown(
                f'<div class="lp-card" style="border-top:3px solid {ROLE_COLOR[r]}">'
                f'<div class="lp-muted">Selected service</div>'
                f'<div style="font-family:JetBrains Mono,monospace;font-weight:600;margin:4px 0 10px;word-break:break-all">{esc(sel)}</div>'
                f'<span class="lp-chip" style="color:{ROLE_COLOR[r]};border-color:{ROLE_COLOR[r]}66">{ROLE_LABEL[r]}</span>'
                f'<div class="lp-muted" style="margin-top:12px">Errors <b style="color:{C["text"]}">{n.get("error_count", 0):,}</b> · '
                f'Severity <b style="color:{C["text"]}">{float(n.get("severity", 0)):.2f}</b></div>'
                f'<div class="lp-muted">First error <b style="color:{C["text"]}">{esc(str(n.get("first_error_time", "—"))[:19])}</b></div>'
                f'<div class="lp-muted" style="margin-top:12px">Upstream ({len(ins)})</div>'
                + ("".join(f'<span class="lp-tag" title="{esc(e["source"])}">{esc(e["source"])}</span>' for e in ins) or '<span class="lp-muted">none</span>')
                + f'<div class="lp-muted" style="margin-top:8px">Downstream ({len(outs)})</div>'
                + ("".join(f'<span class="lp-tag" title="{esc(e["target"])}">{esc(e["target"])}</span>' for e in outs) or '<span class="lp-muted">none</span>')
                + '<div class="lp-muted" style="margin-top:10px">First events</div>'
                + "".join(f'<div class="lp-log" style="--lc:{C["red"] if ev.get("severity") in ("ERROR", "FATAL") else C["accent"]}">'
                          f'{esc(str(ev.get("timestamp", ""))[:19])} · {esc(str(ev.get("event", ""))[:180])}</div>' for ev in evs)
                + "</div>",
                unsafe_allow_html=True,
            )

        tl = rca.get("timeline_events", [])
        if tl:
            with st.expander(f"Incident timeline · {len(tl)} correlated events", expanded=False):
                td = pd.DataFrame(tl)
                td["t"] = pd.to_datetime(td["timestamp"], errors="coerce", format="mixed")
                td["sev"] = td.get("severity", pd.Series(["INFO"] * len(td))).fillna("INFO")
                sev_c = {"FATAL": C["red"], "ERROR": C["orange"], "WARNING": C["yellow"], "INFO": C["accent"]}
                ft = go.Figure()
                for sv, grp in td.groupby("sev"):
                    ft.add_trace(go.Scatter(
                        x=grp["t"], y=grp["service"], mode="markers", name=sv,
                        marker=dict(size=11, color=sev_c.get(sv, C["muted"]), symbol="circle",
                                    line=dict(color="white", width=0.8)),
                        hovertext=[esc(x)[:160] for x in grp["event"]], hovertemplate="%{x}<br>%{hovertext}<extra></extra>",
                    ))
                base_layout(ft, height=80 + 45 * td["service"].nunique(),
                            yaxis=dict(gridcolor="rgba(148,163,184,0.08)"), xaxis=dict(gridcolor="rgba(148,163,184,0.06)"))
                st.plotly_chart(ft, width="stretch", config={"displaylogo": False})

    section("AI Advisor · Why & what next", "From advisor_report.json (P4 LangGraph agents)")
    adv_raw = data["advisor"]
    report = adv_raw.get(ds) if isinstance(adv_raw, dict) else None
    if report:
        src = "P4 multi-agent advisor"
    else:
        banner("<b>advisor_report.json</b> isn't merged yet — showing a rule-based advisor built from the RCA graph, "
               "anomalies and forecast. It will be replaced automatically once P4 lands.")
        report = heuristic_advisor(ds_label, pred, rca, anoms_all)
        src = "Heuristic fallback"
    conf = float(report.get("confidence", 0) or 0)
    st.markdown(
        f'<div class="lp-why"><div class="k">Executive summary · {esc(src)} · confidence {conf * 100:.0f}%</div>'
        f'<div style="margin:6px 0 14px;font-size:1rem;font-weight:600">{esc(report.get("summary", ""))}</div>'
        f'<div class="k">Why is this happening?</div><div style="margin-top:6px;color:#cbd5e1">'
        f'{report.get("why_happening", "") if src == "Heuristic fallback" else esc(report.get("why_happening", ""))}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    prio_c = {"P1": C["red"], "P2": C["orange"], "P3": C["accent"]}
    for i, a in enumerate(normalize_actions(report), 1):
        pc = prio_c.get(str(a["priority"]), C["accent"])
        st.markdown(
            f'<div class="lp-action"><div class="rank">{i}</div><div class="body">'
            f'<div class="title">{esc(a["action"])}</div><div class="meta">'
            f'<span><span class="lp-chip" style="color:{pc};border-color:{pc}66;padding:2px 8px">{esc(a["priority"])}</span></span>'
            f'<span>Confidence <b style="color:{C["text"]}">{a["confidence"] * 100:.0f}%</b>'
            f'<span class="lp-bar"><i style="width:{max(0, min(100, a["confidence"] * 100)):.0f}%"></i></span></span>'
            f'<span>Expected recovery <b style="color:{C["text"]}">{esc(a["expected_recovery"])}</b></span>'
            f"</div></div></div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Tab 3
# ---------------------------------------------------------------------------
with tab3:
    hist_key = f"chat_{ds}"
    st.session_state.setdefault(hist_key, [])
    agent_live = p4_agents is not None and hasattr(p4_agents, "ask_logs")
    section("What's with your logs?",
            "Answered by p4_agents.ask_logs" if agent_live else "p4_agents not merged — answering with local pandas search")

    quick = ["What's with your logs?", "Which service is the root cause?", "How much time until failure?"]
    qc = st.columns(len(quick) + 1)
    pending = None
    for col, q in zip(qc, quick):
        if col.button(q, key=f"q_{ds}_{q}", width="stretch"):
            pending = q
    if qc[-1].button("Clear chat", key=f"clear_{ds}", width="stretch"):
        st.session_state[hist_key] = []
        st.rerun()

    # History renders above the input box, like a normal chat client.
    chat_box = st.container()
    example = "ciod socket errors" if ds == "bgl" else "instance spawn errors"
    typed = st.chat_input(f"Ask about {ds_label} logs — e.g. '{example}' or 'what happened to {at_risk}'")
    question = typed or pending

    if not st.session_state[hist_key] and not question:
        chat_box.markdown(
            f'<div class="lp-card" style="text-align:center;padding:36px 20px;margin-top:10px">'
            f'<div style="font-size:2rem">💬</div><div style="font-weight:700;margin-top:6px">Ask anything about the {esc(ds_label)} logs</div>'
            f'<div class="lp-muted" style="margin-top:6px">Pick a quick prompt above or type a question below. '
            f'Keywords like a service name, an error phrase or an instance id search all {len(logs):,} log lines.</div></div>',
            unsafe_allow_html=True,
        )

    if question:
        st.session_state[hist_key].append({"role": "user", "content": question})
        with st.spinner("Analyzing logs…"):
            st.session_state[hist_key].append(ask(question, ds, ds_label, data, logs, anoms_all, rca))

    for msg in st.session_state[hist_key]:
        with chat_box.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "⚡"):
            st.markdown(msg["content"])
            if msg.get("table"):
                st.dataframe(pd.DataFrame(msg["table"]), width="stretch", hide_index=True,
                             height=min(320, 38 + 35 * len(msg["table"])))
            if msg.get("source"):
                st.caption(msg["source"])

st.markdown(
    f'<div class="lp-foot"><div>Data: <b>P1</b> ingest · <b>P2</b> detector &amp; predictor · <b>P3</b> RCA graph'
    f' · <b>P4</b> advisor{"" if os.path.exists(_abs(ADVISOR_REPORT_PATH)) else " (fallback)"}</div>'
    f'<div>LogPulse · Bosch Predictive Incident Intelligence · rendered {datetime.now():%H:%M:%S}</div></div>',
    unsafe_allow_html=True,
)
