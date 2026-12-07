"""End-to-end tests: the headless runner on a fresh dataset, and the dashboard booting."""

from __future__ import annotations

import json
import shutil

import pytest

from conftest import REPO_ROOT, ROOT_SERVICE


def test_runner_processes_a_new_dataset_folder(tmp_path, incident_log, quiet_log):
    from scripts.run_pipeline import run_input_dir

    in_dir, out_dir = tmp_path / "input", tmp_path / "output"
    in_dir.mkdir()
    shutil.copy(incident_log, in_dir / "Live Test-1.log")
    shutil.copy(quiet_log, in_dir / "quiet.log")
    (in_dir / "broken.log").write_text("\n\n", encoding="utf-8")   # unparseable: must not stop the others
    (in_dir / "notes.pdf").write_bytes(b"%PDF")                     # unsupported: ignored

    results = run_input_dir(in_dir, out_dir)
    by_file = {r["source_file"]: r for r in results}
    assert set(by_file) == {"Live Test-1.log", "quiet.log", "broken.log"}
    assert "error" in by_file["broken.log"]

    live = by_file["Live Test-1.log"]
    assert live["dataset"] == "live_test_1"
    assert live["anomalies"] > 0 and live["root_cause_services"] == [ROOT_SERVICE]
    assert live["risk_level"] in {"HIGH", "CRITICAL"}
    assert live["advisor"] == "rule_based"  # LLM disabled in tests; keys are optional
    for name in ("unified_logs.csv", "metrics_5min.csv", "anomalies.json", "predictions.json",
                 "rca_graph.json", "advisor_report.json", "summary.json"):
        assert (out_dir / "live_test_1" / name).exists(), name
    report = json.loads((out_dir / "live_test_1" / "advisor_report.json").read_text())["live_test_1"]
    assert report["recommended_actions"]

    assert by_file["quiet.log"]["anomalies"] == 0
    assert by_file["quiet.log"]["risk_level"] == "LOW"


def test_runner_cli_exit_codes(tmp_path, incident_log):
    from scripts.run_pipeline import main

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    shutil.copy(incident_log, in_dir)
    assert main(["--input", str(in_dir), "--output", str(tmp_path / "out")]) == 0
    assert main(["--input", str(tmp_path / "missing")]) == 2


def test_dashboard_boots_on_builtin_data():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "p5_ui" / "app.py"), default_timeout=180)
    at.run()
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_dashboard_upload_pipeline_runs_on_new_logs(incident_log):
    pytest.importorskip("streamlit")
    import sys

    sys.path.insert(0, str(REPO_ROOT / "p5_ui"))
    import core

    bundle = core.run_custom_upload_pipeline(incident_log.read_bytes(), incident_log.name)
    assert len(bundle["logs"]) > 0
    assert any(a.get("status") != "Normal Traffic Spike (Suppressed)" for a in bundle["anomalies"])
    assert bundle["rca"]["custom_upload"]["root_cause_services"] == [ROOT_SERVICE]
