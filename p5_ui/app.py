"""LogPulse incident dashboard (P5).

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

# Report-style palette: warm paper, charcoal ink, one navy accent.
# Red / amber / green / blue are reserved for status and RCA roles.
C = {
    "paper": "#F5F4F0",
    "white": "#FFFFFF",
    "line": "#DEDBD3",
    "line_soft": "#EAE7E0",
    "ink": "#1D2125",
    "muted": "#62676D",
    "faint": "#8E9399",
    "accent": "#1F3A5F",
    "red": "#B83A2E",
    "amber": "#C27C0E",
    "green": "#2E7D4F",
    "blue": "#2F5F8F",
    "grey": "#8A8F95",
}
RISK_COLOR = {"LOW": C["green"], "MEDIUM": C["amber"], "HIGH": C["red"], "CRITICAL": C["red"]}
ROLE_COLOR = {"root_cause": C["red"], "propagator": C["amber"], "victim": C["blue"], "service": C["grey"]}
ROLE_LABEL = {"root_cause": "Root cause", "propagator": "Propagator", "victim": "Victim", "service": "Service"}
DATASETS = {"OpenStack": "openstack", "BGL": "bgl"}

# Light theme without a repo-level .streamlit/config.toml.
try:
    from streamlit import config as _st_config

    _st_config.set_option("theme.base", "light")
    _st_config.set_option("theme.primaryColor", C["accent"])
    _st_config.set_option("theme.backgroundColor", C["paper"])
    _st_config.set_option("theme.secondaryBackgroundColor", "#ECEAE4")
    _st_config.set_option("theme.textColor", C["ink"])
except Exception:
    pass


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


st.set_page_config(
    page_title="LogPulse · Incident dashboard",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="collapsed",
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
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, .stApp, .stMarkdown, button, input, textarea, [data-baseweb] {{
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
    font-feature-settings: "tnum" 1;
}}
.stApp {{ background: {C['paper']}; color: {C['ink']}; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stToolbar"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"],
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {{
    display: none !important;
}}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1280px; }}
.stMarkdown p, .stMarkdown li {{ font-size: 14px; line-height: 1.6; color: {C['ink']}; }}
.stMarkdown code {{
    font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; color: {C['accent']};
    background: #ECEAE4; border-radius: 3px; padding: 1px 4px;
}}
label p, [data-testid="stWidgetLabel"] p {{ font-size: 12px !important; color: {C['muted']} !important; font-weight: 500 !important; }}

/* Tabs: plain underline navigation */
.stTabs [data-baseweb="tab-list"] {{ gap: 28px; border-bottom: 1px solid {C['line']}; }}
.stTabs [data-baseweb="tab"] {{
    height: 42px; padding: 0; background: transparent; color: {C['muted']}; font-size: 14px; font-weight: 500;
}}
.stTabs [aria-selected="true"] {{ color: {C['ink']} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {C['ink']}; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* Buttons: quiet outlines */
.stButton > button {{
    border-radius: 4px; border: 1px solid {C['line']}; background: {C['white']}; color: {C['ink']};
    font-weight: 500; font-size: 13px; box-shadow: none;
}}
.stButton > button:hover {{ border-color: {C['accent']}; color: {C['accent']}; background: {C['white']}; }}
.stButton > button[kind="primary"] {{ background: {C['accent']}; border-color: {C['accent']}; color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: #16304F; color: #fff; }}

/* Expanders as hairline rows */
div[data-testid="stExpander"] details {{
    border: none; border-bottom: 1px solid {C['line']}; border-radius: 0; background: transparent;
}}
div[data-testid="stExpander"] summary {{ padding-left: 0; }}
div[data-testid="stExpander"] summary p {{ font-size: 14px; }}

/* Chat */
div[data-testid="stChatMessage"] {{ background: transparent; padding: 10px 0; border-bottom: 1px solid {C['line_soft']}; border-radius: 0; }}

/* Page furniture */
.lp-top {{ display:flex; justify-content:space-between; align-items:baseline; padding-bottom:12px;
    border-bottom:1px solid {C['line']}; margin-bottom:14px; }}
.lp-mark {{ font-weight:600; font-size:15px; letter-spacing:-0.01em; color:{C['ink']}; }}
.lp-mark span {{ color:{C['faint']}; font-weight:400; }}
.lp-top .r {{ font-size:12px; color:{C['faint']}; }}
.lp-title {{ margin: 18px 0 4px; }}
.lp-title h1 {{ font-size: 28px; font-weight: 600; margin: 0; padding: 0; color:{C['ink']}; letter-spacing:-0.015em; }}
.lp-title .status {{ font-size: 14px; color: {C['muted']}; margin-top: 4px; }}
.lp-dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; vertical-align:1px; }}
.lp-h {{ font-size: 15px; font-weight: 600; color: {C['ink']}; margin: 34px 0 10px; }}
.lp-sub {{ font-size: 12px; color: {C['faint']}; font-weight: 400; margin-left: 8px; }}
.lp-note {{ font-size: 12.5px; color: {C['faint']}; margin: 2px 0 10px; }}
.lp-muted {{ font-size: 13px; color: {C['muted']}; }}

.lp-stats {{ display:grid; grid-template-columns: repeat(4, 1fr); border-top:1px solid {C['line']}; border-bottom:1px solid {C['line']}; margin-top: 20px; }}
.lp-stat {{ padding: 16px 18px 14px; border-left: 1px solid {C['line']}; min-width: 0; }}
.lp-stat:first-child {{ border-left: none; padding-left: 0; }}
.lp-stat .l {{ font-size: 12.5px; color: {C['muted']}; }}
.lp-stat .v {{ font-size: 30px; font-weight: 500; color: {C['ink']}; margin-top: 4px; line-height:1.15;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.lp-stat .v.mono {{ font-family:'IBM Plex Mono', monospace; font-size: 18px; padding: 9px 0 5px; }}
.lp-stat .s {{ font-size: 12px; color: {C['faint']}; margin-top: 4px; }}
@media (max-width: 760px) {{
    .lp-stats {{ grid-template-columns: repeat(2, 1fr); }}
    .lp-stat:nth-child(3) {{ border-left:none; padding-left:0; }}
}}

.lp-rows {{ border-top: 1px solid {C['line']}; }}
.lp-row {{ display:flex; align-items:center; gap:10px; padding: 8px 0; border-bottom: 1px solid {C['line_soft']}; font-size: 13px; }}
.lp-row .n {{ font-family:'IBM Plex Mono', monospace; font-size: 12.5px; color:{C['ink']}; flex:1; min-width:0;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.lp-row .m {{ color:{C['muted']}; white-space:nowrap; }}
.lp-row .k {{ color:{C['faint']}; width: 84px; text-align:right; white-space:nowrap; }}

.lp-big {{ font-size: 44px; font-weight: 500; color:{C['ink']}; line-height:1; }}
.lp-kv {{ display:flex; gap: 32px; margin-top: 14px; }}
.lp-kv .l {{ font-size:12.5px; color:{C['muted']}; }}
.lp-kv .v {{ font-size:16px; font-weight:500; color:{C['ink']}; margin-top:2px; }}
.lp-list {{ margin: 10px 0 0; padding-left: 18px; color:{C['ink']}; font-size:13.5px; line-height:1.6; }}
.lp-list li {{ margin-bottom: 4px; }}

.lp-log {{ font-family:'IBM Plex Mono', monospace; font-size:12px; color:{C['ink']}; background:{C['white']};
    border:1px solid {C['line_soft']}; border-radius:3px; padding:6px 10px; margin:6px 0; white-space:pre-wrap; word-break:break-word; }}

.lp-summary {{ font-size: 17px; font-weight: 500; color:{C['ink']}; line-height:1.5; max-width: 900px; }}
.lp-why {{ font-size: 14px; color:{C['ink']}; line-height:1.7; max-width: 900px; margin-top: 10px; }}
.lp-act {{ display:flex; gap:16px; padding: 14px 0; border-bottom: 1px solid {C['line_soft']}; }}
.lp-act .i {{ font-size: 20px; font-weight: 500; color:{C['faint']}; width: 22px; line-height:1.2; }}
.lp-act .t {{ font-size: 14px; color:{C['ink']}; line-height:1.5; }}
.lp-act .m {{ font-size: 12.5px; color:{C['muted']}; margin-top: 4px; }}

.lp-foot {{ display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap; margin-top:48px; padding-top:12px;
    border-top:1px solid {C['line']}; font-size:12px; color:{C['faint']}; }}
.lp-foot .ok {{ color:{C['green']}; }}
.lp-foot .fb {{ color:{C['amber']}; }}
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
        return "Critical", C["red"]
    if score >= 60:
        return "High", C["red"]
    if score >= 40:
        return "Medium", C["amber"]
    return "Low", C["grey"]


def heading(title: str, sub: str = "") -> None:
    extra = f'<span class="lp-sub">{esc(sub)}</span>' if sub else ""
    st.markdown(f'<div class="lp-h">{esc(title)}{extra}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="lp-note">{text}</div>', unsafe_allow_html=True)


def dot(color: str) -> str:
    return f'<span class="lp-dot" style="background:{color}"></span>'


def base_layout(fig: go.Figure, height: int = 360, **kw: Any) -> go.Figure:
    layout: Dict[str, Any] = dict(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=C["muted"], size=12),
        margin=dict(l=4, r=4, t=28, b=4),
        height=height,
        hoverlabel=dict(bgcolor=C["white"], bordercolor=C["line"], font=dict(family="IBM Plex Sans", size=12, color=C["ink"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=C["muted"], size=12)),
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
# Top bar and controls
# ---------------------------------------------------------------------------
data = load_all()

SOURCES = [
    ("metrics", METRICS_PATH),
    ("logs", UNIFIED_LOGS_PATH),
    ("anomalies", ANOMALIES_PATH),
    ("predictions", PREDICTIONS_PATH),
    ("rca graph", RCA_GRAPH_PATH),
    ("advisor", ADVISOR_REPORT_PATH),
]
agents_ready = p4_agents is not None and hasattr(p4_agents, "ask_logs")
pipeline_ready = p4_agents is not None and hasattr(p4_agents, "run_incident_pipeline")

st.markdown(
    '<div class="lp-top"><div class="lp-mark">LogPulse <span>/ Incident intelligence</span></div>'
    '<div class="r">Bosch predictive incident hackathon · P5 dashboard</div></div>',
    unsafe_allow_html=True,
)

cc1, cc2, cc3 = st.columns([1.1, 1.8, 1.1], vertical_alignment="bottom")
with cc1:
    ds_label = st.segmented_control("Dataset", list(DATASETS), default="OpenStack", key="ds_label") or "OpenStack"
with cc2:
    min_sev = st.slider("Minimum anomaly severity (0–100)", 0, 100, 0, step=5, key="min_sev")
with cc3:
    if st.button("Run multi-agent pipeline", type="primary", width="stretch",
                 help="Calls p4_agents.run_incident_pipeline(dataset) when P4 is merged; otherwise reloads the JSON outputs."):
        ds_run = DATASETS[ds_label]
        if pipeline_ready:
            with st.spinner(f"Running agents on {ds_label}…"):
                try:
                    p4_agents.run_incident_pipeline(ds_run)
                    st.session_state["_pipeline_msg"] = f"Pipeline finished for {ds_label}."
                except Exception as exc:
                    st.session_state["_pipeline_msg"] = f"Pipeline failed: {exc}"
        else:
            st.session_state["_pipeline_msg"] = "p4_agents is not merged yet, so the latest JSON outputs were reloaded."
        st.cache_data.clear()
        st.rerun()
if "_pipeline_msg" in st.session_state:
    st.toast(st.session_state.pop("_pipeline_msg"))

ds = DATASETS[ds_label]

# ---------------------------------------------------------------------------
# Per-dataset views
# ---------------------------------------------------------------------------
metrics = data["metrics"][data["metrics"]["dataset"] == ds].copy()
logs = data["logs"][data["logs"]["dataset"] == ds]
anoms_all, anoms_live = dataset_anomalies(data, ds)
anoms = sorted([a for a in anoms_all if a["severity_score"] >= min_sev], key=lambda a: -a["severity_score"])
rca, rca_live = dataset_rca(data, ds, logs)
pred = (data["predictions"] or {}).get(ds) if isinstance(data["predictions"], dict) else None

risk = (pred or {}).get("risk_level", "UNKNOWN")
risk_c = RISK_COLOR.get(risk, C["grey"])
span = ""
if not metrics.empty:
    span = f"{metrics['time_bucket'].min():%d %b %Y %H:%M} – {metrics['time_bucket'].max():%d %b %Y %H:%M}"

roots = rca.get("root_cause_services") or []
if roots:
    at_risk, at_src = roots[0], "root cause in the RCA graph" if rca_live else "earliest failing service"
elif anoms_all and anoms_all[0]["affected_services"]:
    at_risk = pd.Series([s for a in anoms_all for s in a["affected_services"]]).mode()[0]
    at_src = "most affected by anomalies"
else:
    at_risk, at_src = "—", "no errors observed"

status_bits = [f'{dot(risk_c)}<b style="color:{risk_c};font-weight:600">{esc(risk.title())} risk</b>']
if pred:
    status_bits.append(f"{float(pred.get('failure_probability', 0)) * 100:.1f}% failure probability")
status_bits.append(f"{len(anoms_all)} anomaly windows")
status_bits.append(esc(span))
st.markdown(
    f'<div class="lp-title"><h1>{esc(ds_label)}</h1><div class="status">{" &nbsp;·&nbsp; ".join(status_bits)}</div></div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["Day 1 · Log explorer", "Day 2 · Prediction & root cause", "Ask the logs"])

# ---------------------------------------------------------------------------
# Tab 1: log explorer and early detection
# ---------------------------------------------------------------------------
with tab1:
    total_logs = int(metrics["total_logs"].sum()) if not metrics.empty else len(logs)
    total_err = int(metrics["error_count"].sum()) if not metrics.empty else int(logs["is_error"].sum())
    err_rate = (total_err / total_logs * 100) if total_logs else 0.0
    peak_rate = float(metrics["error_rate"].max() * 100) if not metrics.empty else 0.0

    st.markdown(
        f'<div class="lp-stats">'
        f'<div class="lp-stat"><div class="l">Total logs</div><div class="v">{total_logs:,}</div>'
        f'<div class="s">{len(metrics)} five-minute windows</div></div>'
        f'<div class="lp-stat"><div class="l">Error rate</div><div class="v">{err_rate:.2f}%</div>'
        f'<div class="s">{total_err:,} errors · peak {peak_rate:.1f}%</div></div>'
        f'<div class="lp-stat"><div class="l">Detected anomalies</div><div class="v">{len(anoms)}</div>'
        f'<div class="s">{"of " + str(len(anoms_all)) + " at severity ≥ " + str(min_sev) if min_sev else "windows flagged"}</div></div>'
        f'<div class="lp-stat"><div class="l">Primary at-risk service</div>'
        f'<div class="v mono" title="{esc(at_risk)}">{esc(at_risk)}</div><div class="s">{esc(at_src)}</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    heading("Traffic and error rate", "per five-minute window")
    if not anoms_live:
        note("anomalies.json is not merged yet, so the markers below come from a rolling z-score on metrics_5min.csv.")
    if metrics.empty:
        note("metrics_5min.csv is missing. Run <code>python p1_data/ingest.py</code> first.")
    else:
        mb = metrics.copy()
        mb["bucket_s"] = mb["time_bucket"].dt.strftime("%Y-%m-%d %H:%M")
        # Buckets are sparse (days-long gaps), so plot them as evenly spaced categories.
        mb["xl"] = mb["time_bucket"].dt.strftime("%d %b %H:%M")
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=mb["xl"], y=mb["total_logs"], name="Logs", marker=dict(color="#CDD1D6"),
            customdata=np.stack([mb["bucket_s"], mb["error_count"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>%{y:,} logs · %{customdata[1]:,} errors<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=mb["xl"], y=mb["error_rate"] * 100, name="Error rate", yaxis="y2", mode="lines",
            line=dict(color=C["accent"], width=1.8),
            hovertemplate="%{x}<br>Error rate %{y:.2f}%<extra></extra>",
        ))
        if anoms:
            ad = pd.DataFrame(anoms)
            ad["t"] = pd.to_datetime(ad["time_bucket"])
            ad = ad.merge(mb[["time_bucket", "error_rate", "xl"]], left_on="t", right_on="time_bucket", how="inner")
            ad["y"] = ad["error_rate"].fillna(0) * 100
            ad["svc"] = ad["affected_services"].apply(lambda s: ", ".join(s) or "—")
            fig.add_trace(go.Scatter(
                x=ad["xl"], y=ad["y"], name="Anomaly", yaxis="y2", mode="markers",
                marker=dict(symbol="diamond", size=11, color=C["red"], line=dict(color=C["white"], width=1)),
                customdata=np.stack([ad["severity_score"], ad["svc"]], axis=-1),
                hovertemplate="<b>Anomaly</b> · %{x}<br>Severity %{customdata[0]:.1f}<br>%{customdata[1]}<extra></extra>",
            ))
        base_layout(
            fig, height=380, bargap=0.25, hovermode="x unified",
            xaxis=dict(type="category", showgrid=False, linecolor=C["line"], tickangle=0, tickfont=dict(size=11),
                       tickvals=list(mb["xl"].iloc[::max(1, len(mb) // 6)])),
            yaxis=dict(title=dict(text="logs", font=dict(size=11)), gridcolor=C["line_soft"], zeroline=False),
            yaxis2=dict(title=dict(text="error rate %", font=dict(size=11)), overlaying="y", side="right",
                        showgrid=False, zeroline=False, rangemode="tozero"),
        )
        st.plotly_chart(fig, width="stretch", key=f"timeline_{ds}",
                        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})

        heading("Window drill-down")
        anom_ts = {pd.to_datetime(a["time_bucket"]): a for a in anoms_all}
        opts = sorted(anom_ts, key=lambda t: -anom_ts[t]["severity_score"]) + \
            [t for t in mb.sort_values("error_count", ascending=False)["time_bucket"] if t not in anom_ts]

        def _fmt(t: pd.Timestamp) -> str:
            if t in anom_ts:
                return f"{t:%d %b %H:%M} · anomaly {anom_ts[t]['severity_score']:.0f}"
            n = int(mb.loc[mb["time_bucket"] == t, "error_count"].iloc[0])
            return f"{t:%d %b %H:%M} · {n} errors"

        d1, d2 = st.columns([1, 2.2], gap="large")
        with d1:
            picked = st.selectbox("Window", opts, format_func=_fmt, key=f"win_{ds}")
            win = logs[logs["bucket"] == picked]
            st.markdown(
                f'<div class="lp-kv"><div><div class="l">Logs</div><div class="v">{len(win):,}</div></div>'
                f'<div><div class="l">Errors</div><div class="v">{int(win["is_error"].sum()):,}</div></div>'
                f'<div><div class="l">Services</div><div class="v">{win["service"].nunique()}</div></div></div>',
                unsafe_allow_html=True,
            )
            if not win.empty:
                sv = win.groupby("service")["is_error"].agg(["count", "sum"]).sort_values(["sum", "count"], ascending=False).head(6)
                rows = "".join(
                    f'<div class="lp-row"><span class="n" title="{esc(s)}">{esc(s)}</span>'
                    f'<span class="m">{int(r["count"]):,}</span>'
                    f'<span class="k" style="color:{C["red"] if r["sum"] else C["faint"]}">{int(r["sum"])} err</span></div>'
                    for s, r in sv.iterrows()
                )
                st.markdown(f'<div class="lp-rows" style="margin-top:16px">{rows}</div>', unsafe_allow_html=True)
        with d2:
            show = win.sort_values(["is_error", "ts"], ascending=[False, True]).head(200)
            st.dataframe(show[["timestamp", "service", "level", "raw_message"]], width="stretch", height=330,
                         hide_index=True)

    heading("Early warning signals", f"{len(anoms)} windows, most severe first")
    if not anoms:
        note("No anomaly windows at this severity. Lower the severity filter to see more.")
    for a in anoms:
        band, _ = severity_band(a["severity_score"])
        svcs = ", ".join(a.get("affected_services") or []) or "unattributed"
        t = pd.to_datetime(a["time_bucket"])
        with st.expander(f"**{a['severity_score']:.1f}** {band}  ·  {t:%d %b %Y %H:%M}  ·  {svcs}"):
            st.markdown(f'<div class="lp-muted">{esc(a.get("reason", ""))}</div>', unsafe_allow_html=True)
            logs_html = "".join(f'<div class="lp-log">{esc(l)}</div>' for l in a.get("evidence_logs") or [])
            st.markdown(logs_html or '<div class="lp-note">No evidence snippets attached.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tab 2: prediction, root cause and remediation
# ---------------------------------------------------------------------------
with tab2:
    g = nx.DiGraph()
    for n in rca.get("nodes", []):
        g.add_node(n["id"])
    for e in rca.get("edges", []):
        g.add_edge(e["source"], e["target"])
    node_map = {n["id"]: n for n in rca.get("nodes", [])}

    f1, f2 = st.columns([1.15, 1], gap="large")
    with f1:
        heading("Failure forecast")
        if not pred:
            note("predictions.json is not merged yet. This is a rough estimate from the latest error rate, not a trend model.")
            last = metrics.tail(12)
            prob = float(min(1.0, last["error_rate"].mean() * 10)) if not last.empty else 0.0
            ttf, slope = None, None
            drivers = ["Estimate: 10× the mean error rate of the last 12 windows."]
        else:
            prob = float(pred.get("failure_probability", 0.0))
            ttf = pred.get("time_to_failure_minutes")
            slope = pred.get("trend_slope")
            drivers = pred.get("drivers", [])
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            number=dict(suffix="%", font=dict(size=34, color=C["ink"], family="IBM Plex Sans")),
            title=dict(text="Failure probability", font=dict(size=12, color=C["muted"])),
            gauge=dict(
                shape="bullet", axis=dict(range=[0, 100], tickfont=dict(size=10, color=C["faint"])),
                bar=dict(color=risk_c, thickness=0.45), bgcolor=C["white"], borderwidth=0,
                steps=[dict(range=[0, 25], color="#EEF3EF"), dict(range=[25, 50], color="#F6F1E6"),
                       dict(range=[50, 75], color="#F6ECE6"), dict(range=[75, 100], color="#F4E5E3")],
            ),
            domain=dict(x=[0.28, 1], y=[0, 1]),
        ))
        st.plotly_chart(base_layout(gauge, height=110, margin=dict(l=4, r=12, t=8, b=8)), width="stretch",
                        config={"displayModeBar": False})
        ttf_txt = f"{ttf:.0f} min" if isinstance(ttf, (int, float)) else "Not projected"
        st.markdown(
            f'<div class="lp-kv">'
            f'<div><div class="l">Time to failure</div><div class="v">{ttf_txt}</div></div>'
            f'<div><div class="l">Risk level</div><div class="v" style="color:{risk_c}">{esc(risk.title())}</div></div>'
            f'<div><div class="l">Trend slope</div><div class="v">{f"{slope:+.5f}" if isinstance(slope, (int, float)) else "—"}</div></div>'
            f"</div>"
            + ('' if isinstance(ttf, (int, float)) else
               '<div class="lp-note" style="margin-top:8px">No countdown: the error trend is flat or falling.</div>')
            + '<ul class="lp-list">' + "".join(f"<li>{esc(d)}</li>" for d in drivers) + "</ul>",
            unsafe_allow_html=True,
        )

    with f2:
        services = sorted(set(logs["service"].dropna().unique()) | set(node_map))
        err_counts = logs[logs["is_error"] == 1]["service"].value_counts()

        def health(svc: str) -> Tuple[int, str, int]:
            n = node_map.get(svc, {})
            ec = int(n.get("error_count", err_counts.get(svc, 0)) or 0)
            if n.get("is_root_cause") or n.get("role") == "root_cause" or float(n.get("severity", 0)) >= 0.5:
                return 0, C["red"], ec
            if ec > 0:
                return 1, C["amber"], ec
            return 2, C["green"], ec

        hs = sorted(((s, *health(s)) for s in services), key=lambda x: (x[1], -x[3]))
        bad = [h for h in hs if h[1] < 2]
        good = [h for h in hs if h[1] == 2]
        heading("Service health", f"{len(bad)} of {len(hs)} services with errors")
        rows = "".join(
            f'<div class="lp-row">{dot(col)}<span class="n" title="{esc(s)}">{esc(s)}</span>'
            f'<span class="m">{ROLE_LABEL.get(node_map.get(s, {}).get("role", ""), "")}</span>'
            f'<span class="k">{ec:,} errors</span></div>'
            for s, _, col, ec in bad
        )
        if good:
            names = ", ".join(s for s, *_ in good)
            rows += (f'<div class="lp-row">{dot(C["green"])}<span class="n" title="{esc(names)}" style="color:{C["muted"]}">'
                     f'{len(good)} healthy: {esc(names)}</span></div>')
        st.markdown(f'<div class="lp-rows">{rows}</div>', unsafe_allow_html=True)

    heading("Root cause evidence graph", "hover nodes and edge midpoints for lag and evidence")
    if not rca_live:
        note("rca_graph.json is not merged yet. Nodes come from per-service error counts in unified_logs.csv, "
             "with the earliest failing service marked as the suspect and no propagation edges.")
    nodes = rca.get("nodes", [])
    if not nodes:
        note("No erroring services to graph for this dataset.")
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
                pos[nid] = (xi * 1.15, ((len(ids) - 1) / 2 - yi) * 1.25)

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
            width = 0.8 + 2.4 * w / maxw
            ecol = ROLE_COLOR[roles.get(e["source"], "service")]
            fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=ecol, width=width), opacity=0.4))
            annotations.append(dict(x=bx[-4], y=by[-4], ax=bx[-7], ay=by[-7], xref="x", yref="y", axref="x", ayref="y",
                                    showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=max(1.0, width * 0.6),
                                    arrowcolor=ecol, opacity=0.7, text=""))
            mid_x.append(bx[15])
            mid_y.append(by[15])
            ev_txt = esc(str(e.get("evidence_snippet", "") or "")[:220])
            ev_txt = "<br>".join(ev_txt[i:i + 80] for i in range(0, len(ev_txt), 80))
            lag = e.get("avg_lag_sec")
            mid_txt.append(
                f"<b>{esc(e['source'])} → {esc(e['target'])}</b><br>{esc(e.get('relation', 'propagates_to'))} · weight {w:g}"
                + (f"<br>average lag {float(lag):.1f}s" if lag is not None else "")
                + (f"<br><span style='color:{C['muted']}'>{ev_txt}</span>" if ev_txt else "")
            )
        if mid_x:
            fig.add_trace(go.Scatter(x=mid_x, y=mid_y, mode="markers", showlegend=False,
                                     marker=dict(size=6, color=C["white"], line=dict(color=C["faint"], width=1)),
                                     hovertext=mid_txt, hoverinfo="text"))

        maxe = max([n.get("error_count", 0) for n in nodes] or [1]) or 1
        for r in used:
            ids = cols_by_role[r]
            ns = [node_map[i] for i in ids]
            fig.add_trace(go.Scatter(
                x=[pos[i][0] for i in ids], y=[pos[i][1] for i in ids], mode="markers", name=ROLE_LABEL[r],
                marker=dict(size=[18 + 26 * np.sqrt(n.get("error_count", 0) / maxe) for n in ns], color=ROLE_COLOR[r],
                            line=dict(color=C["white"], width=2)),
                hovertext=[
                    f"<b>{esc(n['id'])}</b><br>{ROLE_LABEL[r]} · {n.get('error_count', 0):,} errors"
                    f"<br>severity {float(n.get('severity', 0)):.2f}<br>first error {esc(str(n.get('first_error_time', '—'))[:19])}"
                    for n in ns
                ],
                hoverinfo="text",
            ))
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        for xi, r in enumerate(used):
            annotations.append(dict(x=xi * 1.15, y=max(ys) + 0.62, text=ROLE_LABEL[r].upper(), showarrow=False,
                                    font=dict(size=11, color=C["muted"])))
        for nid, (x, y) in pos.items():
            short = nid if len(nid) <= 30 else "…" + nid[-29:]
            annotations.append(dict(x=x, y=y, yshift=-30, text=short, showarrow=False,
                                    font=dict(size=11, color=C["ink"], family="IBM Plex Mono, monospace"),
                                    bgcolor="rgba(245,244,240,0.92)"))
        base_layout(fig, height=max(380, 120 * max(len(v) for v in cols_by_role.values()) + 110),
                    annotations=annotations, dragmode="pan",
                    xaxis=dict(visible=False, range=[min(xs) - 0.6, max(xs) + 0.6]),
                    yaxis=dict(visible=False, range=[min(ys) - 0.9, max(ys) + 0.75]))

        gcol, dcol = st.columns([2.3, 1], gap="large")
        with gcol:
            if not rca.get("edges"):
                note("No propagation edges were found for this dataset: these services failed independently.")
            st.plotly_chart(fig, width="stretch", key=f"rca_{ds}",
                            config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
        with dcol:
            default_sel = (rca.get("root_cause_services") or [nodes[0]["id"]])[0]
            node_ids = [default_sel] + [n["id"] for n in nodes if n["id"] != default_sel]
            sel = st.selectbox("Inspect service", node_ids, key=f"node_{ds}",
                               format_func=lambda i: f"{i}  ({ROLE_LABEL[roles.get(i, 'service')].lower()})")
            n = node_map.get(sel, {})
            r = roles.get(sel, "service")
            ins = [e["source"] for e in rca.get("edges", []) if e["target"] == sel]
            outs = [e["target"] for e in rca.get("edges", []) if e["source"] == sel]
            evs = [e for e in rca.get("timeline_events", []) if e.get("service") == sel][:3]
            st.markdown(
                f'<div style="margin-top:6px">{dot(ROLE_COLOR[r])}<span style="font-weight:600">{ROLE_LABEL[r]}</span></div>'
                f'<div class="lp-kv" style="gap:24px"><div><div class="l">Errors</div><div class="v">{n.get("error_count", 0):,}</div></div>'
                f'<div><div class="l">Severity</div><div class="v">{float(n.get("severity", 0)):.2f}</div></div></div>'
                f'<div class="lp-muted" style="margin-top:12px">First error {esc(str(n.get("first_error_time", "—"))[:19])}</div>'
                f'<div class="lp-muted" style="margin-top:8px"><b>Upstream:</b> {esc(", ".join(ins) or "none")}</div>'
                f'<div class="lp-muted" style="margin-top:4px"><b>Downstream:</b> {esc(", ".join(outs) or "none")}</div>'
                + "".join(f'<div class="lp-log">{esc(str(ev.get("timestamp", ""))[:19])}  {esc(str(ev.get("event", ""))[:160])}</div>'
                          for ev in evs),
                unsafe_allow_html=True,
            )

        tl = rca.get("timeline_events", [])
        if tl:
            with st.expander(f"Incident timeline ({len(tl)} correlated events)"):
                td = pd.DataFrame(tl)
                td["t"] = pd.to_datetime(td["timestamp"], errors="coerce", format="mixed")
                td["sev"] = td["severity"].fillna("INFO") if "severity" in td else "INFO"
                sev_c = {"FATAL": C["red"], "ERROR": C["red"], "WARNING": C["amber"], "INFO": C["grey"]}
                ft = go.Figure()
                for sv, grp in td.groupby("sev"):
                    ft.add_trace(go.Scatter(
                        x=grp["t"], y=grp["service"], mode="markers", name=sv,
                        marker=dict(size=9, color=sev_c.get(sv, C["grey"]), line=dict(color=C["white"], width=1)),
                        hovertext=[esc(x)[:160] for x in grp["event"]], hovertemplate="%{x}<br>%{hovertext}<extra></extra>",
                    ))
                base_layout(ft, height=80 + 42 * td["service"].nunique(),
                            yaxis=dict(gridcolor=C["line_soft"], tickfont=dict(family="IBM Plex Mono", size=11)),
                            xaxis=dict(gridcolor=C["line_soft"]))
                st.plotly_chart(ft, width="stretch", config={"displaylogo": False})

    heading("AI advisor: why it is happening and what to do next")
    adv_raw = data["advisor"]
    report = adv_raw.get(ds) if isinstance(adv_raw, dict) else None
    if report:
        why_html = esc(report.get("why_happening", ""))
        src = "P4 multi-agent advisor"
    else:
        report = heuristic_advisor(ds_label, pred, rca, anoms_all)
        why_html = report["why_happening"]  # built from escaped parts
        src = "rule-based fallback until advisor_report.json is merged"
    conf = float(report.get("confidence", 0) or 0)
    note(f"Source: {esc(src)} · overall confidence {conf * 100:.0f}%")
    st.markdown(
        f'<div class="lp-summary">{esc(report.get("summary", ""))}</div><div class="lp-why">{why_html}</div>',
        unsafe_allow_html=True,
    )
    acts = normalize_actions(report)
    st.markdown(
        '<div style="margin-top:18px;border-top:1px solid ' + C["line"] + '">'
        + "".join(
            f'<div class="lp-act"><div class="i">{i}</div><div><div class="t">{esc(a["action"])}</div>'
            f'<div class="m">{esc(a["priority"])} · {a["confidence"] * 100:.0f}% confidence · '
            f'expected recovery {esc(a["expected_recovery"])}</div></div></div>'
            for i, a in enumerate(acts, 1)
        )
        + "</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Tab 3: natural-language Q&A
# ---------------------------------------------------------------------------
with tab3:
    hist_key = f"chat_{ds}"
    st.session_state.setdefault(hist_key, [])
    heading("What's with your logs?",
            "answered by p4_agents" if agents_ready else "answered by local search until p4_agents is merged")

    quick = ["What's with your logs?", "Which service is the root cause?", "How much time until failure?"]
    qc = st.columns([1, 1, 1, 0.6])
    pending = None
    for col, q in zip(qc, quick):
        if col.button(q, key=f"q_{ds}_{q}", width="stretch"):
            pending = q
    if qc[-1].button("Clear", key=f"clear_{ds}", width="stretch"):
        st.session_state[hist_key] = []
        st.rerun()

    chat_box = st.container()
    example = "ciod socket errors" if ds == "bgl" else "instance spawn errors"
    typed = st.chat_input(f"Ask about {ds_label} logs, e.g. '{example}' or 'what happened to {at_risk}'")
    question = typed or pending

    if not st.session_state[hist_key] and not question:
        chat_box.markdown(
            f'<div class="lp-note" style="padding:28px 0">No questions yet. Pick a prompt above or type below. '
            f'Service names, error phrases and instance ids are searched across all {len(logs):,} {esc(ds_label)} log lines.</div>',
            unsafe_allow_html=True,
        )

    if question:
        st.session_state[hist_key].append({"role": "user", "content": question})
        with st.spinner("Searching logs…"):
            st.session_state[hist_key].append(ask(question, ds, ds_label, data, logs, anoms_all, rca))

    for msg in st.session_state[hist_key]:
        avatar = ":material/person:" if msg["role"] == "user" else ":material/insights:"
        with chat_box.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("table"):
                st.dataframe(pd.DataFrame(msg["table"]), width="stretch", hide_index=True,
                             height=min(320, 38 + 35 * len(msg["table"])))
            if msg.get("source"):
                st.caption(msg["source"])

# ---------------------------------------------------------------------------
# Footer: data provenance
# ---------------------------------------------------------------------------
src_bits = [
    f'{name} <span class="{"ok" if os.path.exists(_abs(path)) else "fb"}">'
    f'{"live" if os.path.exists(_abs(path)) else "fallback"}</span>'
    for name, path in SOURCES
]
src_bits.append(f'agents <span class="{"ok" if agents_ready else "fb"}">{"live" if agents_ready else "fallback"}</span>')
st.markdown(
    f'<div class="lp-foot"><div>Sources: {" · ".join(src_bits)}</div><div>LogPulse · P5 dashboard</div></div>',
    unsafe_allow_html=True,
)
