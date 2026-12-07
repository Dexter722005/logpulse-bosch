"""P4: Natural-language log Q&A (Stretch Goal #3).

``ask_logs(question, dataset)`` answers questions such as "What's wrong with
my logs?", "Which service failed first?" or "What should I do next?" using
only the processed logs, P2 anomalies/predictions, P3 RCA graph and the P4
advisor report. Every answer carries citations: artifact references plus
``log_id | timestamp | service | level | message`` lines from unified_logs.csv.

With GEMINI_API_KEY / GROQ_API_KEY the grounded facts are phrased by the LLM;
otherwise (or on any LLM failure) a deterministic template answer is returned.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from p4_agents.data_sources import (  # noqa: E402
    display_name,
    find_log_citations,
    format_log_citation,
    load_advisor_reports,
    logs_for,
    normalize_dataset,
)
from p4_agents.llm import get_llm, invoke_json  # noqa: E402
from p4_agents.workflow import run_incident_pipeline  # noqa: E402

INTENT_PATTERNS: List[Tuple[str, str]] = [
    ("actions", r"\b(do|next|fix|recommend|action|resolve|mitigat|remediat|should)\b"),
    ("root_cause", r"\b(first|root|cause|origin|start|began|why|culprit|propagat|cascade)\b"),
    ("risk", r"\b(risk|predict|forecast|probab|future|will.*fail|time.to.failure|ttf)\b"),
    ("anomalies", r"\b(anomal|spike|when|peak|worst|severity|outlier)\b"),
    ("services", r"\b(service|component|which.*(error|noisy)|most errors)\b"),
]


def _detect_intents(question: str) -> List[str]:
    q = question.lower()
    intents = [name for name, pat in INTENT_PATTERNS if re.search(pat, q)]
    return intents or ["overview"]


def _get_report(ds: str) -> Dict[str, Any]:
    report = load_advisor_reports().get(ds)
    if not isinstance(report, dict) or "summary" not in report:
        report = run_incident_pipeline(ds)
    return report


def _keyword_log_hits(ds: str, question: str, limit: int = 3) -> List[str]:
    """Cite error/warning logs whose message or service matches words from the question."""
    words = [w for w in re.findall(r"[a-zA-Z_.]{4,}", question.lower()) if w not in {
        "what", "which", "with", "logs", "should", "next", "about", "there", "that", "this", "have", "failed", "first",
        "service", "services", "error", "errors", "happening", "wrong", "going",
    }]
    if not words:
        return []
    logs = logs_for(ds)
    bad = logs[(logs["is_error"] == 1) | logs["level"].isin(["WARNING", "ERROR", "FATAL"])]
    pattern = "|".join(re.escape(w) for w in words)
    hits = bad[bad["raw_message"].str.lower().str.contains(pattern) | bad["service"].str.lower().str.contains(pattern)]
    hits = hits.drop_duplicates("raw_message").head(limit)
    return [format_log_citation(row) for _, row in hits.iterrows()]


def _first_error_citations(ds: str, limit: int = 3) -> List[str]:
    logs = logs_for(ds)
    bad = logs[logs["is_error"] == 1].sort_values("timestamp")
    first_per_service = bad.drop_duplicates("service").head(limit)
    return [format_log_citation(row) for _, row in first_per_service.iterrows()]


def _facts(ds: str, intents: List[str], report: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (fact sentences, citations) for the detected intents."""
    name = display_name(ds)
    risk = report.get("risk", {})
    facts: List[str] = []
    cites: List[str] = []

    if "overview" in intents:
        facts.append(report["summary"])
        cites.append(f"advisor_report.json#{ds}.summary")

    if "root_cause" in intents:
        roots = report.get("root_cause_services") or []
        facts.append(
            f"Root cause for {name}: {', '.join(roots) if roots else 'not identified'}. {report['why_happening']}"
        )
        cites += [f"rca_graph.json#{ds}.root_cause_services", f"advisor_report.json#{ds}.why_happening"]
        first_errs = _first_error_citations(ds)
        if first_errs:
            first_svc = first_errs[0].split(" | ")[2]
            facts.append(f"The first service to log an actual ERROR/FATAL line was {first_svc}.")
            cites += first_errs

    if "risk" in intents:
        pct = risk.get("failure_probability_pct")
        ttf = risk.get("time_to_failure_minutes")
        facts.append(
            f"Predicted risk for {name} is {risk.get('risk_level', 'UNKNOWN')} "
            f"({'n/a' if pct is None else f'{pct:.2f}%'} failure probability); "
            + ("no imminent failure is projected because the error trend is stable or recovering."
               if ttf is None else f"projected time to failure ~{ttf:.0f} minutes.")
        )
        cites.append(f"predictions.json#{ds}")

    if "anomalies" in intents:
        from p4_agents.data_sources import load_anomalies

        all_anomalies, src = load_anomalies(ds)
        anomalies = [a for a in all_anomalies if str(a.get("status", "Confirmed Anomaly")) != "Normal Traffic Spike (Suppressed)"]
        top = sorted(anomalies, key=lambda a: a.get("severity_score", 0), reverse=True)[:3]
        if top:
            listing = "; ".join(
                f"{a['time_bucket']} (severity {a['severity_score']:.1f}, {', '.join(a.get('affected_services', [])) or 'n/a'})"
                for a in top
            )
            facts.append(f"{len(anomalies)} anomalies detected in {name}. Most severe: {listing}.")
            cites += [f"{src}#{a['anomaly_id']}" for a in top]
            cites += find_log_citations(ds, [m for a in top for m in a.get("evidence_logs", [])[:1]], limit=3)
        else:
            facts.append(f"No anomalies were detected for {name}.")

    if "services" in intents:
        logs = logs_for(ds)
        bad = logs[(logs["is_error"] == 1)]
        counts = bad["service"].value_counts().head(5)
        if len(counts):
            facts.append(
                f"Services with the most ERROR/FATAL logs in {name}: "
                + ", ".join(f"{svc} ({n})" for svc, n in counts.items()) + "."
            )
            cites.append(f"unified_logs.csv#{ds}.is_error")
            cites += find_log_citations(ds, bad.drop_duplicates("service")["raw_message"].tolist(), limit=3)

    if "actions" in intents:
        actions = report.get("recommended_actions", [])
        lines = [
            f"{i}. [{a['priority']}] {a['action']} (confidence {a['confidence']}%, recovery: {a['expected_recovery']})"
            for i, a in enumerate(actions, start=1)
        ]
        facts.append(f"Recommended next steps for {name}:\n" + "\n".join(lines))
        cites.append(f"advisor_report.json#{ds}.recommended_actions")

    # Always ground in raw log lines
    log_cites = [c for c in cites if c.startswith("log_")]
    if not log_cites:
        extra = _keyword_log_hits(ds, " ".join(intents)) or report.get("evidence_citations", [])[:3]
        cites += extra
    return facts, list(dict.fromkeys(cites))


CHAT_SYSTEM_PROMPT = (
    "You are LogPulse, an SRE assistant. Answer the user's question about their logs using ONLY the provided facts. "
    "Be concise (<=150 words), keep numbers, service names and timestamps exactly as given, and do not add new facts. "
    'Return JSON: {"answer": str}.'
)


def ask_logs(question: str, dataset: str = "openstack") -> Dict[str, Any]:
    """Answer a natural-language question about ``dataset`` ("bgl" / "openstack", any casing)."""
    ds = normalize_dataset(dataset)
    report = _get_report(ds)
    intents = _detect_intents(question or "")
    facts, citations = _facts(ds, intents, report)
    citations = list(dict.fromkeys(citations + _keyword_log_hits(ds, question or "")))
    answer = "\n\n".join(facts)

    llm, provider = get_llm()
    generated_by = "rule_based"
    if llm is not None:
        raw = invoke_json(llm, CHAT_SYSTEM_PROMPT, json.dumps({"question": question, "facts": facts}))
        if isinstance(raw, dict) and isinstance(raw.get("answer"), str) and raw["answer"].strip():
            answer, generated_by = raw["answer"].strip(), provider

    return {
        "answer": answer,
        "citations": citations,
        "dataset": ds,
        "intents": intents,
        "generated_by": generated_by,
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "What's wrong with my logs?"
    ds_arg = sys.argv[1] if len(sys.argv) > 1 else "openstack"
    result = ask_logs(q, ds_arg)
    print(result["answer"])
    print("\nCitations:")
    for c in result["citations"]:
        print(" -", c)
