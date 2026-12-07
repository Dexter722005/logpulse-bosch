"""Shared fixtures: small synthetic log files with a known failure scenario.

The incident file follows the OpenStack log layout. Three services log normal
traffic for two hours; then ``nova.compute.claims`` starts failing with a rising
error count per window, and ``nova.compute.manager`` fails ~20 s after each of
those errors (one root cause, one downstream victim).
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Keep the agents deterministic and offline during tests.
os.environ["LOGPULSE_DISABLE_LLM"] = "1"

START = datetime(2026, 3, 1, 10, 0, 0)
NORMAL_SERVICES = ["nova.osapi_compute.wsgi.server", "nova.scheduler.host_manager", "nova.compute.resource_tracker"]
ROOT_SERVICE = "nova.compute.claims"
VICTIM_SERVICE = "nova.compute.manager"
INCIDENT_START_MIN = 120   # failures begin two hours in
TOTAL_MIN = 150            # file covers 2.5 hours


def _line(ts: datetime, level: str, service: str, msg: str) -> str:
    return f"nova-compute.log {ts:%Y-%m-%d %H:%M:%S}.{ts.microsecond // 1000:03d} 2931 {level} {service} [req-1 - - -] {msg}"


def build_lines(with_incident: bool = True, volume_spike: bool = False) -> list[str]:
    lines = []
    t = START
    end = START + timedelta(minutes=TOTAL_MIN)
    i = 0
    while t < end:
        svc = NORMAL_SERVICES[i % len(NORMAL_SERVICES)]
        lines.append(_line(t, "INFO", svc, f"GET /v2/servers/detail status: 200 len: 1893 time: 0.{120 + i % 50}"))
        i += 1
        t += timedelta(seconds=6)
    if volume_spike:
        # A burst of harmless INFO traffic at minute 60: high volume, zero errors.
        burst_t = START + timedelta(minutes=60)
        for k in range(600):
            lines.append(_line(burst_t + timedelta(milliseconds=400 * k), "INFO", NORMAL_SERVICES[0], "GET /v2/flavors status: 200"))
    if with_incident:
        for w in range((TOTAL_MIN - INCIDENT_START_MIN) // 5):
            window = START + timedelta(minutes=INCIDENT_START_MIN + 5 * w)
            for k in range(4 * (w + 1)):  # 4, 8, 12, ... errors per window: a rising trend
                et = window + timedelta(seconds=5 + 9 * k)
                lines.append(_line(et, "ERROR", ROOT_SERVICE, f"Insufficient compute resources: Free memory {512 - k} MB < requested 2048 MB"))
                lines.append(_line(et + timedelta(seconds=20), "ERROR", VICTIM_SERVICE,
                                   "Instance failed to spawn: ResourceProviderUpdateFailed"))
    lines.sort(key=lambda s: s.split(" ", 3)[1] + " " + s.split(" ", 3)[2])
    return lines


@pytest.fixture(scope="session")
def incident_log(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("logs") / "incident_demo.log"
    path.write_text("\n".join(build_lines()) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def quiet_log(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("logs") / "quiet_with_spike.log"
    path.write_text("\n".join(build_lines(with_incident=False, volume_spike=True)) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def incident_frames(incident_log):
    from p1_data.ingest import process_uploaded_log

    return process_uploaded_log(incident_log.read_bytes(), incident_log.name, dataset_name="incident_demo")


@pytest.fixture(scope="session")
def quiet_frames(quiet_log):
    from p1_data.ingest import process_uploaded_log

    return process_uploaded_log(quiet_log.read_bytes(), quiet_log.name, dataset_name="quiet_demo")
