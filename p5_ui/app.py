"""LogPulse incident dashboard (P5) — entry point.

Run from the repository root:
    streamlit run p5_ui/app.py

Renders the shared masthead (brand, page links, dataset switch, pipeline
button) and routes to one of the pages in ``p5_ui/views``. Every upstream JSON
is optional; pages fall back to ``metrics_5min.csv`` / ``unified_logs.csv``.
"""

from __future__ import annotations

import os
import sys

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import core  # noqa: E402

# Theme: the masthead switch picks Light or Dark. Streamlit's own widget theme is set
# through config (no repo-level .streamlit/config.toml) and only reaches the browser on
# the next run, so a change of mode triggers one extra rerun.
# Mode and dataset live in plain session keys: the widgets that set them can be
# dropped by the theme rerun below, which would otherwise reset them.
st.session_state.setdefault("mode", "Light")
st.session_state.setdefault("dataset", "OpenStack")
MODE = st.session_state["mode"]
core.apply_theme(MODE)
try:
    from streamlit import config as _st_config

    _st_config.set_option("theme.base", MODE.lower())
    _st_config.set_option("theme.primaryColor", core.C["accent"])
    _st_config.set_option("theme.backgroundColor", core.C["paper"])
    _st_config.set_option("theme.secondaryBackgroundColor", core.C["card"])
    _st_config.set_option("theme.textColor", core.C["text"])
except Exception:
    pass

st.set_page_config(page_title="LogPulse", page_icon="◉", layout="wide", initial_sidebar_state="expanded")

st.markdown(core.css(), unsafe_allow_html=True)

V = os.path.join(HERE, "views")
st.session_state.setdefault("uploader_nonce", 0)

with st.sidebar:
    st.markdown("### Custom Log Pipeline")
    st.caption("Upload a file or paste raw logs to run schema normalization & P1 → P4 live.")
    input_mode = st.radio(
        "Input Mode",
        ["Upload File", "Paste Raw Logs"],
        horizontal=True,
        key="custom_input_mode",
        label_visibility="collapsed",
    )

    if input_mode == "Upload File":
        uploaded_file = st.file_uploader(
            "Upload Custom Log File (.log / .csv)",
            type=["log", "txt", "csv"],
            key=f"custom_log_uploader_{st.session_state['uploader_nonce']}",
        )
        if uploaded_file is not None:
            sig = (uploaded_file.name, uploaded_file.size, st.session_state["uploader_nonce"])
            if st.session_state.get("_last_upload_sig") != sig:
                try:
                    with st.spinner(f"Parsing & normalizing {uploaded_file.name}…"):
                        bundle = core.run_custom_upload_pipeline(uploaded_file.getvalue(), uploaded_file.name)
                    if bundle["logs"].empty:
                        st.error(f"Could not extract any log rows from `{uploaded_file.name}`.")
                    else:
                        st.session_state["_last_upload_sig"] = sig
                        st.session_state["dataset"] = "Custom Upload"
                        st.session_state["ds_w"] = "Custom Upload"
                        st.session_state["_pipeline_msg"] = (
                            f"Normalized {uploaded_file.name}: {len(bundle['logs']):,} rows across "
                            f"{len(bundle['metrics'])} windows."
                        )
                        st.rerun()
                except Exception as exc:
                    st.error(f"Failed to process `{uploaded_file.name}`: {exc}")
    else:
        pasted_text = st.text_area(
            "Paste raw log lines",
            height=170,
            key="sb_pasted_logs",
            placeholder="2026-12-07 10:00:01.120 INFO api.gateway: GET /healthz 200\n"
                        "2026-12-07 10:05:12.450 ERROR auth.service: DB connection timeout\n"
                        "2026-12-07 10:05:18.900 FATAL order.api: Upstream auth failed",
        )
        if st.button("Normalize & Analyze Logs", use_container_width=True, key="sb_normalize_btn"):
            if not pasted_text or not pasted_text.strip():
                st.warning("Paste at least one log line first.")
            else:
                try:
                    raw_bytes = pasted_text.encode("utf-8")
                    with st.spinner("Normalizing schema & running P1 → P4…"):
                        bundle = core.run_custom_upload_pipeline(raw_bytes, "pasted_logs.log")
                    if bundle["logs"].empty:
                        st.error("Could not extract any log rows from pasted text.")
                    else:
                        st.session_state["dataset"] = "Custom Upload"
                        st.session_state["ds_w"] = "Custom Upload"
                        st.session_state["_pipeline_msg"] = (
                            f"Normalized {len(bundle['logs']):,} pasted log rows across "
                            f"{len(bundle['metrics'])} windows."
                        )
                        st.rerun()
                except Exception as exc:
                    st.error(f"Normalization failed: {exc}")

    if st.button("Load Sample Multi-Service Log", use_container_width=True, key="sb_sample_log"):
        sample_bytes = core.sample_incident_log_bytes()
        bundle = core.run_custom_upload_pipeline(sample_bytes, "sample_incident.log")
        st.session_state["uploader_nonce"] += 1
        st.session_state["_last_upload_sig"] = ("sample_incident.log", len(sample_bytes), st.session_state["uploader_nonce"])
        st.session_state["dataset"] = "Custom Upload"
        st.session_state["ds_w"] = "Custom Upload"
        st.session_state["_pipeline_msg"] = "Loaded sample_incident.log as Custom Upload."
        st.rerun()

    custom_bundle = st.session_state.get("custom_pipeline")
    if custom_bundle:
        c_logs = custom_bundle["logs"]
        c_metrics = custom_bundle["metrics"]
        c_anoms = [
            a for a in custom_bundle.get("anomalies", [])
            if str(a.get("status", "Confirmed Anomaly")) != "Normal Traffic Spike (Suppressed)"
        ]
        c_supp = [
            a for a in custom_bundle.get("anomalies", [])
            if str(a.get("status", "")) == "Normal Traffic Spike (Suppressed)"
        ]
        c_pred = (custom_bundle.get("predictions") or {}).get("custom_upload") or {}
        st.success(
            f"**Active Upload:** `{custom_bundle['filename']}`\n\n"
            f"- Rows: **{len(c_logs):,}** · Windows: **{len(c_metrics)}**\n"
            f"- Errors: **{int(c_logs['is_error'].sum()) if not c_logs.empty else 0:,}**\n"
            f"- Anomalies: **{len(c_anoms)}** · Suppressed: **{len(c_supp)}**\n"
            f"- Risk: **{c_pred.get('risk_level', 'LOW')}**"
        )
        if st.button("Clear uploaded dataset", use_container_width=True, key="sb_clear_upload"):
            st.session_state.pop("custom_pipeline", None)
            st.session_state.pop("_last_upload_sig", None)
            st.session_state["uploader_nonce"] += 1
            if st.session_state.get("dataset") == "Custom Upload":
                st.session_state["dataset"] = "OpenStack"
                st.session_state["ds_w"] = "OpenStack"
            st.rerun()

    st.divider()
    st.markdown("### Live Incident Simulator")
    if st.button("Simulate Live Incident Stream", use_container_width=True, key="sb_live_replay"):
        st.session_state["_trigger_live_replay"] = True
        st.switch_page(os.path.join(V, "anomalies.py"))

# Keep per-page widget values alive when the user moves between pages.
for _k in ("min_sev",):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]

PAGES = [
    st.Page(os.path.join(V, "overview.py"), title="Overview", url_path="overview", default=True),
    st.Page(os.path.join(V, "explorer.py"), title="Log explorer", url_path="logs"),
    st.Page(os.path.join(V, "anomalies.py"), title="Anomalies", url_path="anomalies"),
    st.Page(os.path.join(V, "root_cause.py"), title="Root cause", url_path="root-cause"),
    st.Page(os.path.join(V, "forecast.py"), title="Forecast", url_path="forecast"),
    st.Page(os.path.join(V, "advisor.py"), title="Advisor", url_path="advisor"),
    st.Page(os.path.join(V, "ask.py"), title="Ask the logs", url_path="ask"),
]
nav = st.navigation(PAGES, position="hidden")

if st.session_state.get("_theme_applied") != MODE:
    st.session_state["_theme_applied"] = MODE
    st.rerun()



def _keep(widget_key: str, state_key: str) -> None:
    if st.session_state.get(widget_key):
        st.session_state[state_key] = st.session_state[widget_key]


with st.container(key="mast"):
    top_l, top_r = st.columns([1.4, 2], vertical_alignment="center")
    with top_l:
        st.markdown('<div class="brand">LogPulse<span>Predictive incident intelligence</span></div>',
                    unsafe_allow_html=True)
    with top_r:
        ds_options = list(core.available_datasets())
        if st.session_state.get("dataset") not in ds_options:
            st.session_state["dataset"] = ds_options[0]
        if st.session_state.get("ds_w") not in ds_options:
            st.session_state["ds_w"] = st.session_state["dataset"]
        st.session_state.setdefault("ds_w", st.session_state["dataset"])
        r1, r2, r3, r4 = st.columns([1.35, 0.9, 1.05, 0.95], vertical_alignment="center")
        with r1:
            st.segmented_control("Dataset", ds_options, key="ds_w",
                                 label_visibility="collapsed", on_change=_keep, args=("ds_w", "dataset"))
        with r2:
            st.segmented_control("Theme", list(core.THEMES), default=st.session_state["mode"], key="mode_w",
                                 label_visibility="collapsed", on_change=_keep, args=("mode_w", "mode"))
        with r3:
            if st.button("Upload / Paste Logs", width="stretch", key="mast_upload_toggle"):
                st.session_state["show_upload_drawer"] = not st.session_state.get("show_upload_drawer", False)
        with r4:
            run = st.button("Run pipeline", width="stretch",
                            help="Calls p4_agents.run_incident_pipeline(dataset) when P4 is merged; otherwise reloads the JSON outputs.")
    links = st.columns([1, 1.15, 1.05, 1.05, 1, 1, 1.15, 2.2])
    for i, (col, page) in enumerate(zip(links, PAGES)):
        with col, st.container(key=f"nav_{i}"):
            st.page_link(page, label=page.title)

# Underline the active page in the masthead.
_active = next((i for i, p in enumerate(PAGES) if p.title == nav.title), 0)
st.markdown(
    f'<style>.st-key-nav_{_active} a {{ border-bottom-color: {core.C["accent2"]} !important; }}'
    f'.st-key-mast .st-key-nav_{_active} a p {{ color: #FFFFFF !important; }}</style>',
    unsafe_allow_html=True,
)

if run:
    label = st.session_state["dataset"]
    ds_map = core.available_datasets()
    if label == "Custom Upload" and st.session_state.get("custom_pipeline"):
        st.session_state["_pipeline_msg"] = "Custom Upload pipeline is already live in memory."
    elif core.pipeline_ready():
        with st.spinner(f"Running agents on {label}…"):
            try:
                core.p4_agents.run_incident_pipeline(ds_map[label])
                st.session_state["_pipeline_msg"] = f"Pipeline finished for {label}."
            except Exception as exc:
                st.session_state["_pipeline_msg"] = f"Pipeline failed: {exc}"
    else:
        st.session_state["_pipeline_msg"] = "p4_agents is not merged yet, so the latest JSON outputs were reloaded."
    st.cache_data.clear()
    st.rerun()
if "_pipeline_msg" in st.session_state:
    st.toast(st.session_state.pop("_pipeline_msg"))

if st.session_state.get("show_upload_drawer", False):
    with st.container(border=True):
        d_hdr, d_close = st.columns([5, 1], vertical_alignment="center")
        d_hdr.markdown("**Custom Log Ingestion & Schema Normalization** — upload a `.log`/`.csv` file or paste raw log lines.")
        if d_close.button("Close", key="close_upload_drawer", use_container_width=True):
            st.session_state["show_upload_drawer"] = False
            st.rerun()

        in_col1, in_col2 = st.columns(2, gap="large")
        with in_col1:
            in_file = st.file_uploader(
                "Upload `.log`, `.txt`, or `.csv` file",
                type=["log", "txt", "csv"],
                key=f"inline_uploader_{st.session_state['uploader_nonce']}",
            )
            if in_file is not None:
                isig = ("inline", in_file.name, in_file.size, st.session_state["uploader_nonce"])
                if st.session_state.get("_last_upload_sig") != isig:
                    try:
                        with st.spinner(f"Normalizing {in_file.name}…"):
                            bundle = core.run_custom_upload_pipeline(in_file.getvalue(), in_file.name)
                        if bundle["logs"].empty:
                            st.error(f"Could not extract any log rows from `{in_file.name}`.")
                        else:
                            st.session_state["_last_upload_sig"] = isig
                            st.session_state["dataset"] = "Custom Upload"
                            st.session_state["ds_w"] = "Custom Upload"
                            st.session_state["_pipeline_msg"] = f"Normalized {in_file.name}: {len(bundle['logs']):,} rows."
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Upload failed: {exc}")
            if st.button("Load Sample Multi-Service Log", key="inline_sample_btn", use_container_width=True):
                sb = core.sample_incident_log_bytes()
                core.run_custom_upload_pipeline(sb, "sample_incident.log")
                st.session_state["dataset"] = "Custom Upload"
                st.session_state["ds_w"] = "Custom Upload"
                st.session_state["_pipeline_msg"] = "Loaded sample_incident.log as Custom Upload."
                st.rerun()

        with in_col2:
            in_paste = st.text_area(
                "Paste raw logs here for live schema normalization",
                height=130,
                key="inline_pasted_logs",
                placeholder="2026-12-07 10:00:01.120 INFO api.gateway: GET /healthz 200\n"
                            "2026-12-07 10:05:12.450 ERROR auth.service: DB connection timeout",
            )
            if st.button("Normalize & Analyze Pasted Logs", key="inline_normalize_btn", use_container_width=True):
                if not in_paste or not in_paste.strip():
                    st.warning("Paste at least one log line first.")
                else:
                    try:
                        bundle = core.run_custom_upload_pipeline(in_paste.encode("utf-8"), "pasted_logs.log")
                        if bundle["logs"].empty:
                            st.error("Could not extract any log rows from pasted text.")
                        else:
                            st.session_state["dataset"] = "Custom Upload"
                            st.session_state["ds_w"] = "Custom Upload"
                            st.session_state["_pipeline_msg"] = f"Normalized {len(bundle['logs']):,} pasted log rows."
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Normalization failed: {exc}")

nav.run()

src_bits = [
    f'{name} <span class="{"ok" if os.path.exists(core._abs(path)) else "fb"}">'
    f'{"live" if os.path.exists(core._abs(path)) else "fallback"}</span>'
    for name, path in core.SOURCES
]
src_bits.append(f'agents <span class="{"ok" if core.agents_ready() else "fb"}">'
                f'{"live" if core.agents_ready() else "fallback"}</span>')
st.markdown(f'<div class="foot"><div>Sources: {" · ".join(src_bits)}</div>'
            f'<div>LogPulse · Bosch predictive incident hackathon</div></div>', unsafe_allow_html=True)
