"""01 · Overview: the incident brief for the selected dataset."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core as K

C = K.C
ctx = K.context(st.session_state.get("dataset") or "OpenStack")
anoms, pred, rca = ctx["anoms_all"], ctx["pred"], ctx["rca"]
worst = max(anoms, key=lambda a: a["severity_score"]) if anoms else None
prob = float(pred.get("failure_probability", 0)) * 100 if pred else None

lede = (f'{K.esc(ctx["ds_label"])} produced <b>{ctx["total_logs"]:,} log lines</b> between {K.esc(ctx["span"])}. '
        f'<b>{ctx["total_err"]:,}</b> were errors ({ctx["err_rate"]:.2f}%), and <b>{len(anoms)}</b> five-minute windows '
        f'were flagged as anomalous.')
if ctx["at_risk"] != "—":
    lede += f' The trouble starts at <b>{K.esc(ctx["at_risk"])}</b>.'
K.page_head("01", "Incident brief", lede)

st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
if ctx["metrics"].empty:
    K.note("metrics_5min.csv is missing. Run <code>python p1_data/ingest.py</code> first.")
else:
    st.plotly_chart(K.incident_strip(ctx["metrics"], anoms, height=110), width="stretch",
                    config={"displayModeBar": False}, key=f"strip_{ctx['ds']}")
    K.note("Each band is one five-minute window, darker means a higher error rate. "
           "Triangles mark anomaly windows. Hover for detail.")

left, right = st.columns([1, 1.35], gap="large")
with left:
    st.markdown(
        f'<div class="fig" style="color:{ctx["risk_c"]}">{K.esc(ctx["risk"].title())}</div>'
        f'<div class="fig-l">forecast risk level'
        + (f' · {prob:.1f}% failure probability' if prob is not None else "") + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)
    ttf = (pred or {}).get("time_to_failure_minutes")
    K.facts([
        ("Total logs", f'{ctx["total_logs"]:,}', False),
        ("Error rate", f'{ctx["err_rate"]:.2f}%  (peak {ctx["peak_rate"]:.1f}%)', False),
        ("Detected anomalies", str(len(anoms)), False),
        ("Primary at-risk service", ctx["at_risk"], True),
        ("Time to failure", f"{ttf:.0f} min" if isinstance(ttf, (int, float)) else "not projected", False),
    ])

with right:
    K.h2("Where to look next")
    props = [n["id"] for n in rca.get("nodes", []) if n.get("role") == "propagator"]
    top_services = ctx["logs"][ctx["logs"]["is_error"] == 1]["service"].value_counts()
    items = [
        ("02", "Log explorer", "views/explorer.py",
         f'{len(ctx["metrics"])} windows of traffic; busiest error source '
         f'{top_services.index[0] if not top_services.empty else "—"}.'),
        ("03", "Anomalies", "views/anomalies.py",
         f'worst window {pd.to_datetime(worst["time_bucket"]):%d %b %H:%M}, severity {worst["severity_score"]:.1f}.'
         if worst else "no anomaly windows detected."),
        ("04", "Root cause", "views/root_cause.py",
         f'{ctx["at_risk"]} fails first; {len(props)} services pass it on.' if ctx["at_risk"] != "—" else "no erroring services."),
        ("05", "Forecast", "views/forecast.py",
         (pred.get("drivers") or ["see the trend model"])[0] if pred else "predictions.json not merged yet."),
        ("06", "Advisor", "views/advisor.py", "why it is happening and a ranked list of fixes."),
        ("07", "Ask the logs", "views/ask.py", "type a question; it searches every log line."),
    ]
    for num, title, path, desc in items:
        c1, c2 = st.columns([0.09, 0.91], vertical_alignment="top")
        c1.markdown(f'<div class="muted" style="font-family:IBM Plex Mono,monospace;padding-top:7px">{num}</div>',
                    unsafe_allow_html=True)
        with c2:
            st.page_link(path, label=title)
            st.markdown(f'<div class="muted" style="margin:-10px 0 8px">{K.esc(desc)}</div>', unsafe_allow_html=True)

K.h2("1. Data Exploration & Schema (Milestone 1)",
     "Unified schema normalization, parsed telemetry coverage, top failing services, and severity distribution.")
logs = ctx["logs"]
metrics = ctx["metrics"]

with st.expander("1. Data Exploration & Schema (Milestone 1)", expanded=True):
    k1, k2, k3, k4, k5 = st.columns(5)
    t_start = str(logs["timestamp"].min())[:19] if not logs.empty else "—"
    t_end = str(logs["timestamp"].max())[:19] if not logs.empty else "—"
    k1.metric("Total Parsed Log Rows", f"{len(logs):,}")
    k2.metric("Time Span (Start → End)", f"{t_start[:10]} → {t_end[:10]}" if not logs.empty else "—")
    k3.metric("Active Services Count", f"{int(logs['service'].nunique()) if not logs.empty else 0}")
    k4.metric("Total Error Events", f"{int(logs['is_error'].sum()) if not logs.empty else 0:,}")
    k5.metric("5-Minute Telemetry Windows", f"{len(metrics):,}")
    if not logs.empty:
        st.caption(f"Full time span: `{t_start}` → `{t_end}`")

    if not logs.empty:
        sample_row = logs.loc[logs["is_error"] == 1].head(1)
        if sample_row.empty:
            sample_row = logs.head(1)
        s = sample_row.iloc[0]

        st.markdown("**Schema Normalization Preview (Raw → Structured Unified Schema)**")
        p_raw, p_struct = st.columns([1.2, 1.3], gap="medium")
        with p_raw:
            st.caption("Raw Log Snippet (`raw_message`)")
            st.code(str(s["raw_message"]), language="text")
        with p_struct:
            st.caption("Normalized Structured Fields (`unified_logs.csv`)")
            st.json(
                {
                    "log_id": str(s.get("log_id", "")),
                    "dataset": str(s["dataset"]),
                    "timestamp": str(s["timestamp"]),
                    "service": str(s["service"]),
                    "level": str(s["level"]),
                    "is_error": int(s["is_error"]),
                    "label": int(s["label"]),
                }
            )

        st.markdown("**First 25 Structured Log Rows**")
        preview_cols = [c for c in ("log_id", "timestamp", "service", "level", "is_error", "label", "raw_message") if c in logs.columns]
        st.dataframe(logs[preview_cols].head(25), width="stretch", height=260, hide_index=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Normalized unified_logs.csv",
                data=logs[[c for c in ("log_id", "dataset", "timestamp", "service", "level", "is_error", "label", "raw_message") if c in logs.columns]].to_csv(index=False).encode("utf-8"),
                file_name=f"{ctx['ds']}_unified_logs.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"dl_logs_{ctx['ds']}",
            )
        with dl2:
            st.download_button(
                "Download Aggregated metrics_5min.csv",
                data=metrics.to_csv(index=False).encode("utf-8"),
                file_name=f"{ctx['ds']}_metrics_5min.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"dl_metrics_{ctx['ds']}",
            )

        c_svc, c_lvl = st.columns(2, gap="large")
        with c_svc:
            err_by_svc = (
                logs.groupby("service", as_index=False)["is_error"]
                .sum()
                .rename(columns={"is_error": "error_count"})
                .sort_values("error_count", ascending=False)
                .head(10)
            )
            fig_svc = go.Figure(
                go.Bar(
                    x=err_by_svc["error_count"],
                    y=err_by_svc["service"],
                    orientation="h",
                    marker_color=C["red"],
                    hovertemplate="<b>%{y}</b><br>%{x:,} errors<extra></extra>",
                )
            )
            K.base_layout(
                fig_svc,
                height=290,
                title=dict(text="Top Services by Error Volume", font=dict(size=14, color=C["text"])),
                yaxis=dict(autorange="reversed", tickfont=dict(family="IBM Plex Mono", size=11)),
                xaxis=dict(title="error_count", gridcolor=C["line_soft"]),
            )
            st.plotly_chart(fig_svc, width="stretch", config={"displayModeBar": False}, key=f"eda_svc_{ctx['ds']}")

        with c_lvl:
            lvl_counts = logs["level"].value_counts().reset_index()
            lvl_counts.columns = ["level", "count"]
            lvl_colors = {
                "FATAL": C["red"],
                "CRITICAL": C["red"],
                "SEVERE": C["red"],
                "ERROR": C["red"],
                "WARNING": C["amber"],
                "WARN": C["amber"],
                "INFO": C["accent"],
            }
            fig_lvl = go.Figure(
                go.Bar(
                    x=lvl_counts["level"],
                    y=lvl_counts["count"],
                    marker_color=[lvl_colors.get(str(lv).upper(), C["grey"]) for lv in lvl_counts["level"]],
                    hovertemplate="<b>%{x}</b><br>%{y:,} logs<extra></extra>",
                )
            )
            K.base_layout(
                fig_lvl,
                height=290,
                title=dict(text="Log Severity Level Distribution", font=dict(size=14, color=C["text"])),
                yaxis=dict(title="count", gridcolor=C["line_soft"]),
                xaxis=dict(showgrid=False),
            )
            st.plotly_chart(fig_lvl, width="stretch", config={"displayModeBar": False}, key=f"eda_lvl_{ctx['ds']}")
