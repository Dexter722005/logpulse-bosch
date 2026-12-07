"""P4: 4-agent LangGraph incident pipeline (Stretch Goal #5).

    log_analyst_agent -> anomaly_prediction_agent -> rca_correlator_agent -> advisor_agent

Each agent enriches a typed ``IncidentState``. The advisor uses Gemini or Groq
when an API key is configured and otherwise (or on any LLM failure) a
deterministic rule-based advisor, so the live demo cannot crash.

Output: ``data/processed/advisor_report.json`` keyed by lowercase dataset
(``"bgl"``, ``"openstack"``).

Run:  python p4_agents/workflow.py            # both datasets
      python p4_agents/workflow.py openstack  # one dataset (merged into the file)
"""

from __future__ import annotations

import operator
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from p4_agents.data_sources import (  # noqa: E402
    DATASETS,
    display_name,
    find_log_citations,
    load_advisor_reports,
    load_anomalies,
    load_prediction,
    load_rca,
    logs_for,
    metrics_for,
    normalize_dataset,
    write_advisor_reports,
)
from p4_agents.llm import get_llm, invoke_json  # noqa: E402

MAX_ACTIONS = 5
TOP_ANOMALIES = 3
PRIORITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class IncidentState(TypedDict, total=False):
    dataset: str
    display_name: str
    log_summary: Dict[str, Any]
    anomaly_summary: Dict[str, Any]
    rca_summary: Dict[str, Any]
    report: Dict[str, Any]
    sources: Annotated[Dict[str, str], operator.or_]
    agent_trace: Annotated[List[Dict[str, Any]], operator.add]


def _fmt_pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def _fmt_ttf(minutes: Optional[float]) -> str:
    if minutes is None:
        return "no imminent failure projected (error trend stable or recovering)"
    return f"~{minutes:.0f} min to projected failure"


def _elapsed_ms(t0: float) -> int:
    return max(1, int(round((time.perf_counter() - t0) * 1000)))


# ---------------------------------------------------------------------------
# Node 1: Log analyst
# ---------------------------------------------------------------------------
def log_analyst_agent(state: IncidentState) -> IncidentState:
    t0 = time.perf_counter()
    ds = state["dataset"]
    m = metrics_for(ds)
    logs = logs_for(ds)

    error_buckets = m[m["error_count"] > 0]
    baseline = m[m["error_count"] == 0] if len(error_buckets) < len(m) else m
    spike = m.loc[m["error_rate"].idxmax()] if not m.empty else None
    err_logs = logs[(logs["is_error"] == 1)]

    summary = {
        "total_logs": int(len(logs)),
        "time_range": [str(logs["timestamp"].min()), str(logs["timestamp"].max())] if len(logs) else [],
        "buckets": int(len(m)),
        "error_buckets": int(len(error_buckets)),
        "total_errors": int(m["error_count"].sum()),
        "baseline": {
            "median_logs_per_bucket": float(baseline["total_logs"].median()) if len(baseline) else 0.0,
            "median_error_rate": float(baseline["error_rate"].median()) if len(baseline) else 0.0,
        },
        "spike": None
        if spike is None
        else {
            "time_bucket": str(spike["time_bucket"]),
            "error_rate": float(spike["error_rate"]),
            "error_count": int(spike["error_count"]),
            "total_logs": int(spike["total_logs"]),
        },
        "active_services": logs["service"].value_counts().head(8).to_dict(),
        "error_services": err_logs["service"].value_counts().to_dict(),
        "level_counts": logs["level"].value_counts().to_dict(),
    }
    peak_txt = f"peak error rate {_fmt_pct(summary['spike']['error_rate'])} at {summary['spike']['time_bucket']}" if summary["spike"] else "no error peak"
    handoff = (
        f"Profiled {summary['total_logs']:,} logs across {summary['buckets']} 5-min windows "
        f"({summary['total_errors']:,} errors, {peak_txt}) and handed baseline metrics to anomaly_prediction_agent."
    )
    return {
        "log_summary": summary,
        "sources": {"metrics": "metrics_5min.csv"},
        "agent_trace": [{"step": 1, "agent": "log_analyst_agent", "elapsed_ms": _elapsed_ms(t0), "handoff_summary": handoff}],
    }


# ---------------------------------------------------------------------------
# Node 2: Anomaly + prediction synthesizer
# ---------------------------------------------------------------------------
def anomaly_prediction_agent(state: IncidentState) -> IncidentState:
    t0 = time.perf_counter()
    ds = state["dataset"]
    all_anomalies, anom_src = load_anomalies(ds)
    prediction, pred_src = load_prediction(ds)

    anomalies = [a for a in all_anomalies if str(a.get("status", "Confirmed Anomaly")) != "Normal Traffic Spike (Suppressed)"]
    suppressed = [a for a in all_anomalies if str(a.get("status", "")) == "Normal Traffic Spike (Suppressed)"]

    ranked = sorted(anomalies, key=lambda a: float(a.get("severity_score", 0.0)), reverse=True)
    prob = prediction.get("failure_probability")
    summary = {
        "anomaly_count": len(anomalies),
        "suppressed_spikes_count": len(suppressed),
        "max_severity": float(ranked[0]["severity_score"]) if ranked else 0.0,
        "first_anomaly": min((a["time_bucket"] for a in anomalies), default=None),
        "last_anomaly": max((a["time_bucket"] for a in anomalies), default=None),
        "top_anomalies": ranked[:TOP_ANOMALIES],
        "affected_services": sorted({s for a in anomalies for s in a.get("affected_services", [])}),
        "risk_level": str(prediction.get("risk_level", "LOW")).upper(),
        "failure_probability": float(prob) if prob is not None else None,
        "time_to_failure_minutes": prediction.get("time_to_failure_minutes"),
        "trend_slope": prediction.get("trend_slope"),
        "drivers": prediction.get("drivers", []),
    }
    handoff = (
        f"Confirmed {len(anomalies)} anomaly window(s) (suppressed {len(suppressed)} benign traffic spike(s)); "
        f"assessed {summary['risk_level']} risk ({_fmt_pct(summary['failure_probability'])}) and handed off to rca_correlator_agent."
    )
    return {
        "anomaly_summary": summary,
        "sources": {"anomalies": anom_src, "predictions": pred_src},
        "agent_trace": [{"step": 2, "agent": "anomaly_prediction_agent", "elapsed_ms": _elapsed_ms(t0), "handoff_summary": handoff}],
    }


# ---------------------------------------------------------------------------
# Node 3: RCA correlator
# ---------------------------------------------------------------------------
def rca_correlator_agent(state: IncidentState) -> IncidentState:
    t0 = time.perf_counter()
    ds = state["dataset"]
    rca, rca_src = load_rca(ds)

    nodes = rca.get("nodes", [])
    roots = list(rca.get("root_cause_services", [])) or [n["id"] for n in nodes if n.get("is_root_cause")]
    edges = sorted(rca.get("edges", []), key=lambda e: float(e.get("weight", 0)), reverse=True)
    timeline = sorted(rca.get("timeline_events", []), key=lambda e: str(e.get("timestamp", "")))
    root_set = set(roots)
    cascade = [e for e in edges if e.get("source") in root_set] or edges

    summary = {
        "root_cause_services": roots,
        "nodes": [
            {k: n.get(k) for k in ("id", "role", "error_count", "severity", "first_error_time", "is_root_cause")}
            for n in sorted(nodes, key=lambda n: str(n.get("first_error_time", "")))
        ],
        "cascade_edges": [
            {k: e.get(k) for k in ("source", "target", "weight", "relation", "avg_lag_sec")} for e in cascade[:5]
        ],
        "first_events": timeline[:5],
        "failure_order": [n["id"] for n in sorted(nodes, key=lambda n: str(n.get("first_error_time", "~")))],
    }
    root_txt = ", ".join(roots) if roots else "none"
    handoff = (
        f"Traced {len(nodes)} erroring service(s) across {len(edges)} cascade edge(s); "
        f"isolated root cause [{root_txt}] and handed evidence graph to advisor_agent."
    )
    return {
        "rca_summary": summary,
        "sources": {"rca_graph": rca_src},
        "agent_trace": [{"step": 3, "agent": "rca_correlator_agent", "elapsed_ms": _elapsed_ms(t0), "handoff_summary": handoff}],
    }


# ---------------------------------------------------------------------------
# Node 4: Advisor (LLM + deterministic fallback)
# ---------------------------------------------------------------------------
# (regex over evidence text, action, priority, confidence, expected_recovery)
ACTION_RULES = [
    (
        r"failed to read message prefix on control stream|CioStream socket",
        "Check compute-node <-> I/O-node control-stream connectivity for ciod (socket/network health on the "
        "reporting I/O nodes) and restart ciod on nodes with broken streams.",
        "HIGH", 85, "15-30 min after ciod restart and socket recovery",
    ),
    (
        r"invalid or missing program image|ciod: Error loading",
        "Verify the job executables exist and are readable on the shared filesystem (e.g. /p/gb2, /home) and "
        "resubmit the failing jobs with corrected binary paths.",
        "HIGH", 90, "Immediate once jobs are resubmitted with valid images",
    ),
    (
        r"chdir\(.*\) failed",
        "Confirm user working directories / parallel-filesystem mounts are present on I/O nodes before job launch.",
        "MEDIUM", 75, "~10 min after remount or path fix",
    ),
    (
        r"TLB error|parity error|machine check|instruction address",
        "Run hardware diagnostics on nodes raising kernel TLB/parity interrupts and drain repeat offenders from "
        "the scheduler.",
        "HIGH", 70, "1-4 h (node drain and hardware swap)",
    ),
    (
        r"_run_image_cache_manager_pass|_list_backing_images|imagecache\.py",
        "Fix the failing nova image-cache periodic task: inspect the traceback on the compute host and check "
        "permissions/disk on /var/lib/nova/instances.",
        "HIGH", 80, "Next periodic-task cycle (~40 min)",
    ),
    (
        r"Unknown base file",
        "Audit /var/lib/nova/instances/_base: reconcile orphaned base images with the image cache manager and "
        "verify shared instance storage health.",
        "MEDIUM", 80, "Next image-cache pass (~40 min)",
    ),
    (
        r"synchronizing instance power states|instances in the database",
        "Reconcile DB vs hypervisor instance state on the compute node (check for orphaned/deleted VMs, then "
        "restart nova-compute).",
        "MEDIUM", 70, "~10 min after nova-compute restart",
    ),
    (
        r"nova\.compute\.claims|Insufficient|No valid host",
        "Review compute-host resource claims (RAM/disk/vCPU) on the root-cause host; rebalance or scale out "
        "before scheduling new instances.",
        "MEDIUM", 65, "Immediate for new spawns after capacity is freed",
    ),
]


def _evidence_corpus(state: IncidentState) -> str:
    a, r = state["anomaly_summary"], state["rca_summary"]
    parts: List[str] = list(r["root_cause_services"])
    for anomaly in a["top_anomalies"]:
        parts += anomaly.get("evidence_logs", []) + [anomaly.get("reason", "")]
    for ev in r["first_events"]:
        parts += [str(ev.get("event", "")), str(ev.get("service", ""))]
    parts += [str(s) for s in state["log_summary"]["error_services"]]
    # Also scan the dataset's top distinct error messages so rules see the full picture
    logs = logs_for(state["dataset"])
    parts += logs.loc[logs["is_error"] == 1, "raw_message"].value_counts().head(10).index.tolist()
    return "\n".join(parts)


def _rule_based_actions(state: IncidentState) -> List[Dict[str, Any]]:
    a, r = state["anomaly_summary"], state["rca_summary"]
    corpus = _evidence_corpus(state)
    actions: List[Dict[str, Any]] = []
    for pattern, action, priority, conf, recovery in ACTION_RULES:
        if re.search(pattern, corpus, flags=re.IGNORECASE):
            actions.append({"action": action, "priority": priority, "confidence": conf, "expected_recovery": recovery})

    risk = a["risk_level"]
    roots = ", ".join(r["root_cause_services"]) or "the noisiest service"
    if risk in {"HIGH", "CRITICAL"}:
        actions.append({
            "action": f"Open a {risk} incident and page on-call for {roots}; freeze deployments until error rate normalizes.",
            "priority": "CRITICAL" if risk == "CRITICAL" else "HIGH",
            "confidence": 85,
            "expected_recovery": _fmt_ttf(a["time_to_failure_minutes"]),
        })
    actions.append({
        "action": f"Add a rolling error-rate alert on {roots} and watch the next 12 five-minute windows for recurrence "
        f"(current failure probability {_fmt_pct(a['failure_probability'])}).",
        "priority": "MEDIUM" if risk in {"MEDIUM", "HIGH", "CRITICAL"} else "LOW",
        "confidence": 80,
        "expected_recovery": "Continuous monitoring; confirms recovery within ~1 h",
    })
    actions.sort(key=lambda x: (PRIORITY_ORDER.get(x["priority"], 9), -x["confidence"]))
    return actions[:MAX_ACTIONS]


def _confidence(state: IncidentState) -> float:
    src = state.get("sources", {})
    score = 0.55
    score += 0.1 if not src.get("anomalies", "").startswith("fallback") else 0.0
    score += 0.05 if not src.get("predictions", "").startswith("fallback") else 0.0
    score += 0.1 if not src.get("rca_graph", "").startswith("fallback") else 0.0
    score += 0.05 if state["rca_summary"]["cascade_edges"] else 0.0
    score += 0.05 if state["anomaly_summary"]["anomaly_count"] > 0 else 0.0
    return round(min(score, 0.95), 2)


def _rule_based_report(state: IncidentState) -> Dict[str, Any]:
    name = state["display_name"]
    ls, a, r = state["log_summary"], state["anomaly_summary"], state["rca_summary"]
    spike = ls["spike"] or {}
    roots = r["root_cause_services"]
    root_txt = ", ".join(roots) if roots else "no single root-cause service"

    summary = (
        f"{name}: {ls['total_logs']:,} logs over {ls['buckets']} five-minute windows; {ls['total_errors']:,} errors in "
        f"{ls['error_buckets']} windows. P2 flagged {a['anomaly_count']} anomalies (max severity {a['max_severity']:.1f}/100"
        + (f", first at {a['first_anomaly']}" if a["first_anomaly"] else "")
        + f"). Peak error rate {_fmt_pct(spike.get('error_rate'))} at {spike.get('time_bucket', 'n/a')} vs baseline "
        f"{_fmt_pct(ls['baseline']['median_error_rate'])}. Risk is {a['risk_level']} "
        f"({_fmt_pct(a['failure_probability'])} failure probability; {_fmt_ttf(a['time_to_failure_minutes'])})."
    )

    why_parts = [f"RCA points to {root_txt} as the origin."]
    if r["first_events"]:
        ev = r["first_events"][0]
        why_parts.append(f"Earliest correlated event: [{ev.get('timestamp')}] ({ev.get('severity', 'INFO')}) {ev.get('service')}: {str(ev.get('event', ''))[:160]}.")
    if r["cascade_edges"]:
        hops = "; ".join(
            f"{e['source']} -> {e['target']}"
            + (f" (avg lag {e['avg_lag_sec']:.0f}s)" if isinstance(e.get("avg_lag_sec"), (int, float)) else "")
            for e in r["cascade_edges"][:3]
        )
        why_parts.append(f"Errors propagate along: {hops}.")
    if len(r["failure_order"]) > 1:
        why_parts.append(f"Failure order: {' -> '.join(r['failure_order'][:5])}.")
    if a["drivers"]:
        why_parts.append(f"Trend: {a['drivers'][min(2, len(a['drivers']) - 1)]}")
    return {
        "summary": summary,
        "why_happening": " ".join(why_parts),
        "recommended_actions": _rule_based_actions(state),
        "confidence": _confidence(state),
    }


ADVISOR_SYSTEM_PROMPT = (
    "You are a senior SRE incident advisor. Using ONLY the JSON evidence provided, write an incident report. "
    "Do not invent services, timestamps or numbers. Return a single JSON object with keys: "
    '"summary" (2-3 sentences), "why_happening" (2-4 sentences citing root-cause services and evidence), '
    '"recommended_actions" (list of 3-5 objects {"action": str, "priority": "CRITICAL"|"HIGH"|"MEDIUM"|"LOW", '
    '"confidence": int 0-100, "expected_recovery": str}), and "confidence" (float 0-1).'
)


def _validate_llm_report(raw: Optional[dict], fallback: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    summary, why = raw.get("summary"), raw.get("why_happening")
    actions = raw.get("recommended_actions")
    if not (isinstance(summary, str) and isinstance(why, str) and isinstance(actions, list) and actions):
        return None
    clean: List[Dict[str, Any]] = []
    for item in actions[:MAX_ACTIONS]:
        if not isinstance(item, dict) or not str(item.get("action", "")).strip():
            continue
        prio = str(item.get("priority", "MEDIUM")).upper()
        try:
            conf = int(round(float(item.get("confidence", 70))))
        except (TypeError, ValueError):
            conf = 70
        clean.append({
            "action": str(item["action"]).strip(),
            "priority": prio if prio in PRIORITY_ORDER else "MEDIUM",
            "confidence": max(0, min(100, conf)),
            "expected_recovery": str(item.get("expected_recovery", "unknown")),
        })
    if not clean:
        return None
    try:
        conf = float(raw.get("confidence", fallback["confidence"]))
        conf = conf / 100 if conf > 1 else conf
    except (TypeError, ValueError):
        conf = fallback["confidence"]
    return {
        "summary": summary.strip(),
        "why_happening": why.strip(),
        "recommended_actions": clean,
        "confidence": round(max(0.0, min(1.0, conf)), 2),
    }


def advisor_agent(state: IncidentState) -> IncidentState:
    t0 = time.perf_counter()
    baseline = _rule_based_report(state)
    report, generated_by = baseline, "rule_based"

    llm, provider = get_llm()
    if llm is not None:
        import json

        evidence = {
            "dataset": state["display_name"],
            "log_analyst": state["log_summary"],
            "anomaly_prediction": {k: v for k, v in state["anomaly_summary"].items()},
            "rca": state["rca_summary"],
            "rule_based_draft": baseline,
        }
        raw = invoke_json(llm, ADVISOR_SYSTEM_PROMPT, json.dumps(evidence, default=str)[:30000])
        validated = _validate_llm_report(raw, baseline)
        if validated is not None:
            report, generated_by = validated, provider
        else:
            generated_by = f"rule_based (llm {provider} failed)"

    a, r = state["anomaly_summary"], state["rca_summary"]
    evidence_msgs = [str(ev.get("event", "")) for ev in r["first_events"]]
    for anomaly in a["top_anomalies"]:
        evidence_msgs += anomaly.get("evidence_logs", [])
    prob = a["failure_probability"]

    full = {
        "dataset": state["dataset"],
        "display_name": state["display_name"],
        **report,
        "recommended_actions_text": [x["action"] for x in report["recommended_actions"]],
        "risk": {
            "risk_level": a["risk_level"],
            "failure_probability": prob,
            "failure_probability_pct": None if prob is None else round(prob * 100, 2),
            "time_to_failure_minutes": a["time_to_failure_minutes"],
        },
        "root_cause_services": r["root_cause_services"],
        "anomaly_count": a["anomaly_count"],
        "evidence_citations": find_log_citations(state["dataset"], evidence_msgs, limit=6),
        "generated_by": generated_by,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    handoff = (
        f"Synthesized {len(full['recommended_actions'])} prioritized remediation action(s) via {generated_by} "
        f"(confidence {full['confidence'] * 100:.0f}%) with {len(full['evidence_citations'])} grounded log citations."
    )
    return {
        "report": full,
        "agent_trace": [{"step": 4, "agent": "advisor_agent", "elapsed_ms": _elapsed_ms(t0), "handoff_summary": handoff}],
    }


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
AGENT_SEQUENCE = (
    ("log_analyst_agent", log_analyst_agent),
    ("anomaly_prediction_agent", anomaly_prediction_agent),
    ("rca_correlator_agent", rca_correlator_agent),
    ("advisor_agent", advisor_agent),
)


def build_graph():
    """Compile the 4-node LangGraph StateGraph (``None`` if langgraph is not installed)."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return None
    graph = StateGraph(IncidentState)
    for name, fn in AGENT_SEQUENCE:
        graph.add_node(name, fn)
    graph.add_edge(START, AGENT_SEQUENCE[0][0])
    for (src, _), (dst, _) in zip(AGENT_SEQUENCE, AGENT_SEQUENCE[1:]):
        graph.add_edge(src, dst)
    graph.add_edge(AGENT_SEQUENCE[-1][0], END)
    return graph.compile()


_GRAPH = None


def _run_state(dataset: str) -> IncidentState:
    global _GRAPH
    ds = normalize_dataset(dataset)
    initial: IncidentState = {"dataset": ds, "display_name": display_name(ds), "sources": {}, "agent_trace": []}
    if _GRAPH is None:
        _GRAPH = build_graph()
    if _GRAPH is not None:
        return _GRAPH.invoke(initial)
    # Sequential fallback with identical semantics if langgraph is unavailable
    state: Dict[str, Any] = dict(initial)
    for _, fn in AGENT_SEQUENCE:
        update = fn(state)  # type: ignore[arg-type]
        state["sources"] = {**state.get("sources", {}), **update.pop("sources", {})}
        state["agent_trace"] = state.get("agent_trace", []) + update.pop("agent_trace", [])
        state.update(update)
    return state  # type: ignore[return-value]


def run_incident_pipeline(dataset: str, save: bool = True) -> Dict[str, Any]:
    """Run the 4-agent pipeline for one dataset ("bgl"/"BGL"/"openstack"/"OpenStack").

    Returns the dataset's advisor report and (by default) merges it into
    ``advisor_report.json`` without touching other datasets' entries.
    """
    from p4_agents.data_sources import _CUSTOM_STORE

    state = _run_state(dataset)
    report = {**state["report"], "sources": state.get("sources", {}), "agent_trace": state.get("agent_trace", [])}
    if state["dataset"] in _CUSTOM_STORE:
        _CUSTOM_STORE[state["dataset"]]["report"] = report
    elif save:
        reports = load_advisor_reports()
        reports[state["dataset"]] = report
        write_advisor_reports({k: reports[k] for k in sorted(reports)})
    return report


def run_all(save: bool = True) -> Dict[str, Dict[str, Any]]:
    reports = {ds: run_incident_pipeline(ds, save=False) for ds in DATASETS}
    if save:
        write_advisor_reports(reports)
    return reports


if __name__ == "__main__":
    targets = sys.argv[1:]
    results = {t: run_incident_pipeline(t) for t in targets} if targets else run_all()
    for ds, rep in results.items():
        print(f"[{ds}] {rep['generated_by']} | confidence={rep['confidence']} | risk={rep['risk']['risk_level']} "
              f"| roots={rep['root_cause_services']} | actions={len(rep['recommended_actions'])}")
