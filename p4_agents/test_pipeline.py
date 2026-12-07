"""Smoke tests for the P4 agents. Run: python p4_agents/test_pipeline.py  (or: pytest p4_agents/test_pipeline.py)

Forces the deterministic rule-based path (LOGPULSE_DISABLE_LLM=1) so results do
not depend on API keys or network, and checks:
  * both datasets produce a valid advisor_report.json entry (lowercase keys),
  * the CSV fallbacks work when upstream P2/P3 JSONs are missing,
  * ask_logs() returns grounded answers with unified_logs.csv citations.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["LOGPULSE_DISABLE_LLM"] = "1"

from shared.schemas import ADVISOR_REPORT_PATH, AdvisorReport  # noqa: E402

from p4_agents import ask_logs, run_incident_pipeline  # noqa: E402
from p4_agents import data_sources  # noqa: E402
from p4_agents.workflow import AGENT_SEQUENCE, run_all  # noqa: E402

ALLOWED_PRIORITIES = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}


def _check_report(ds: str, report: dict) -> None:
    for key in ("summary", "why_happening", "recommended_actions", "confidence"):
        assert key in report, f"{ds}: missing {key}"
    assert report["summary"].strip() and report["why_happening"].strip()
    assert 0.0 <= report["confidence"] <= 1.0
    assert 1 <= len(report["recommended_actions"]) <= 5
    for action in report["recommended_actions"]:
        assert set(action) == {"action", "priority", "confidence", "expected_recovery"}, action
        assert action["priority"] in ALLOWED_PRIORITIES
        assert isinstance(action["confidence"], int) and 0 <= action["confidence"] <= 100
    # Shared-schema compatible view (recommended_actions as List[str])
    AdvisorReport(**{**report, "recommended_actions": report["recommended_actions_text"]})
    trace = report["agent_trace"]
    assert [t["agent"] for t in trace] == [name for name, _ in AGENT_SEQUENCE]
    for idx, entry in enumerate(trace, start=1):
        assert entry["step"] == idx
        assert isinstance(entry["elapsed_ms"], int) and entry["elapsed_ms"] >= 1
        assert isinstance(entry["handoff_summary"], str) and entry["handoff_summary"].strip()
    assert any(c.startswith("log_") for c in report["evidence_citations"]), f"{ds}: no log citations"


def test_pipeline_both_datasets() -> None:
    run_all()
    path = data_sources.resolve(ADVISOR_REPORT_PATH)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved) == {"bgl", "openstack"}, saved.keys()
    for ds, report in saved.items():
        _check_report(ds, report)
        assert not any(v.startswith("fallback") for v in report["sources"].values()), report["sources"]


def test_dataset_name_normalization() -> None:
    for alias, ds in (("OpenStack", "openstack"), ("BGL", "bgl")):
        report = run_incident_pipeline(alias, save=False)
        assert report["dataset"] == ds


def test_fallbacks_when_upstream_json_missing() -> None:
    real_read = data_sources._read_json
    missing = {data_sources.ANOMALIES_PATH, data_sources.PREDICTIONS_PATH, data_sources.RCA_GRAPH_PATH}
    with mock.patch.object(data_sources, "_read_json", lambda p: None if p in missing else real_read(p)):
        for ds in ("bgl", "openstack"):
            report = run_incident_pipeline(ds, save=False)
            _check_report(ds, report)
            assert all(report["sources"][k].startswith("fallback") for k in ("anomalies", "predictions", "rca_graph"))


def test_ask_logs_grounded() -> None:
    questions = {
        "What's wrong with my logs?": None,
        "Which service failed first?": "root_cause",
        "What should I do next?": "actions",
        "What is the failure risk?": "risk",
        "When was the worst anomaly spike?": "anomalies",
    }
    for ds in ("openstack", "BGL"):
        for question, intent in questions.items():
            result = ask_logs(question, ds)
            assert set(result) >= {"answer", "citations"}
            assert result["answer"].strip(), question
            assert any(c.startswith("log_") for c in result["citations"]), f"{ds}/{question}: no log citations"
            if intent:
                assert intent in result["intents"], (question, result["intents"])
    first = ask_logs("Which service failed first?", "bgl")
    assert "RAS.APP" in first["answer"]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    # Re-write the canonical report last so the fallback test never leaves stale output
    run_all()
    for ds in ("openstack", "bgl"):
        for q in ("Which service failed first?", "What should I do next?"):
            r = ask_logs(q, ds)
            print(f"\n[{ds}] Q: {q}\n{r['answer']}\nCitations: {r['citations'][:4]}")
    print(f"\nAll {len(tests)} tests passed.")
