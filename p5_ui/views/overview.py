"""01 · Overview: the incident brief for the selected dataset."""

import pandas as pd
import streamlit as st

import core as K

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
