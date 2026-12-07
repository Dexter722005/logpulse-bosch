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

st.set_page_config(page_title="LogPulse", page_icon="◉", layout="wide", initial_sidebar_state="auto")

st.markdown(core.css(), unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### LogPulse Controls")
    uploaded_file = st.file_uploader(
        "Upload Custom Log File (.log / .csv)",
        type=["log", "txt", "csv"],
        key="custom_log_uploader",
    )
    if uploaded_file is not None:
        sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("_last_upload_sig") != sig:
            with st.spinner(f"Parsing & analyzing {uploaded_file.name}…"):
                core.run_custom_upload_pipeline(uploaded_file.getvalue(), uploaded_file.name)
                st.session_state["_last_upload_sig"] = sig
                st.session_state["dataset"] = "Custom Upload"
                st.session_state["_pipeline_msg"] = f"Processed {uploaded_file.name} as Custom Upload."
                st.rerun()
        st.caption(f"Active upload: `{uploaded_file.name}`")
        if st.button("Clear uploaded dataset", use_container_width=True):
            st.session_state.pop("custom_pipeline", None)
            st.session_state.pop("_last_upload_sig", None)
            if st.session_state.get("dataset") == "Custom Upload":
                st.session_state["dataset"] = "OpenStack"
            st.rerun()

    st.divider()
    if st.button("Simulate Live Incident Stream", use_container_width=True, key="sb_live_replay"):
        st.session_state["_trigger_live_replay"] = True
        st.switch_page(os.path.join(HERE, "views", "anomalies.py"))

# Keep per-page widget values alive when the user moves between pages.
for _k in ("min_sev",):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]

V = os.path.join(HERE, "views")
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
        r1, r2, r3 = st.columns([1.5, 1.0, 1.0], vertical_alignment="center")
        with r1:
            st.segmented_control("Dataset", ds_options, default=st.session_state["dataset"], key="ds_w",
                                 label_visibility="collapsed", on_change=_keep, args=("ds_w", "dataset"))
        with r2:
            st.segmented_control("Theme", list(core.THEMES), default=st.session_state["mode"], key="mode_w",
                                 label_visibility="collapsed", on_change=_keep, args=("mode_w", "mode"))
        with r3:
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
