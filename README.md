# LogPulse — Predictive Incident Intelligence

LogPulse is a multi-agent predictive incident intelligence platform built for the Bosch Predictive Incident Intelligence Hackathon. It ingests heterogeneous system logs (OpenStack & BlueGene/L), detects early-warning anomalies, forecasts failure risk, constructs root-cause propagation graphs, and generates actionable AI advisor reports in an interactive dashboard.

---

## Team & Module Ownership

Each teammate owns an isolated module folder to enable parallel development via separate branches/PRs without merge conflicts:

| Member | Role / Focus | Module | Outputs / Responsibilities |
| :--- | :--- | :--- | :--- |
| **Shreshth** | Tech Lead & Data Pipeline | `p1_data/`, `shared/` | Schema contracts (`shared/schemas.py`), log ingestion & 5-min metrics (`unified_logs.csv`, `metrics_5min.csv`) |
| **Gaurav** | Anomaly Detection & Forecasting | `p2_anomaly/` | Early-warning anomaly detection & failure risk forecasting (`anomalies.json`, `predictions.json`) |
| **Shivam** | Root Cause Graph | `p3_graph/` | Service dependency & failure propagation RCA graph (`rca_graph.json`) |
| **Adithi** | AI Incident Advisor | `p4_agents/` | Multi-agent / LLM synthesis & remediation recommendations (`advisor_report.json`) |
| **Ashwin** | Interactive Dashboard | `p5_ui/` | Streamlit + Plotly live monitoring, RCA & advisor UI |

---

## Repository Structure

```text
logpulse-bosch/
├── shared/
│   ├── __init__.py
│   └── schemas.py             # Single source of truth: paths & Pydantic contracts
├── data/
│   ├── processed/             # Tracked in Git so teammates have ready-to-use datasets
│   │   ├── unified_logs.csv   # 60,432 normalized OpenStack + BGL log rows (8.46 MB)
│   │   └── metrics_5min.csv   # 126 aggregated 5-minute health metric buckets
│   └── raw/                   # Gitignored local raw archives & extracted logs
├── p1_data/
│   └── ingest.py              # OpenStack & BGL ingestion + 5-min aggregation pipeline
├── p2_anomaly/                # Member 2 workspace
├── p3_graph/                  # Member 3 workspace
├── p4_agents/                 # Member 4 workspace
├── p5_ui/                     # Member 5 workspace
├── requirements.txt
└── .gitignore
```

---

## Quickstart for Teammates

1. **Clone & create your feature branch**
   ```bash
   git clone https://github.com/Dexter722005/logpulse-bosch.git
   cd logpulse-bosch
   git checkout -b feat/<your-module>
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Use the shared contracts**
   Always import paths and Pydantic schemas from `shared/schemas.py` instead of hardcoding filenames or field names:
   ```python
   from shared.schemas import (
       UNIFIED_LOGS_PATH,
       METRICS_PATH,
       ANOMALIES_PATH,
       PREDICTIONS_PATH,
       RCA_GRAPH_PATH,
       ADVISOR_REPORT_PATH,
       AnomalyRecord,
       DatasetPrediction,
       RCAGraph,
       AdvisorReport,
   )
   ```

> **Note:** Processed CSVs are already committed under `data/processed/`. You do **not** need `data/raw/` to develop `p2_anomaly`, `p3_graph`, `p4_agents`, or `p5_ui`.

---

## Shared Data Contracts (`shared/schemas.py`)

| Constant | Path | Producer | Schema / Key Fields |
| :--- | :--- | :--- | :--- |
| `UNIFIED_LOGS_PATH` | `data/processed/unified_logs.csv` | `p1_data` | `log_id`, `dataset`, `timestamp`, `service`, `level`, `is_error`, `label`, `raw_message` |
| `METRICS_PATH` | `data/processed/metrics_5min.csv` | `p1_data` | `dataset`, `time_bucket`, `total_logs`, `error_count`, `error_rate`, `unique_services`, `true_anomaly_count` |
| `ANOMALIES_PATH` | `data/processed/anomalies.json` | `p2_anomaly` | List of `AnomalyRecord`: `anomaly_id`, `dataset`, `time_bucket`, `severity_score`, `affected_services`, `reason`, `evidence_logs` |
| `PREDICTIONS_PATH` | `data/processed/predictions.json` | `p2_anomaly` | Dict keyed by dataset (`DatasetPrediction`): `risk_level`, `failure_probability`, `time_to_failure_minutes`, `trend_slope`, `drivers` |
| `RCA_GRAPH_PATH` | `data/processed/rca_graph.json` | `p3_graph` | Dict keyed by dataset (`RCAGraph`): `nodes`, `edges`, `root_cause_services`, `timeline_events` |
| `ADVISOR_REPORT_PATH` | `data/processed/advisor_report.json` | `p4_agents` | Dict keyed by dataset (`AdvisorReport`): `summary`, `why_happening`, `recommended_actions`, `confidence` |

---

## Re-running Ingestion (Optional)

If you place raw LogHub archives (`OpenStack.tar.gz`, `BGL.zip`) extracted under `data/raw/openstack/` and `data/raw/bgl/`, regenerate the processed datasets with:

```bash
python p1_data/ingest.py
```

Current processed sample stats:
- **OpenStack**: `30,432` rows (`46` errors, `112` anomaly-labeled rows, `11` services)
- **BGL**: `30,000` rows (`2,424` errors, `2,247` alert-labeled rows, `4` services)
