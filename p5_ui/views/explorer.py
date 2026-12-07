"""02 · Log explorer: traffic, error rate and the raw lines behind any window."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core as K

C = K.C
ctx = K.context(st.session_state.get("dataset") or "OpenStack")
metrics, logs, anoms = ctx["metrics"], ctx["logs"], ctx["anoms_all"]

K.page_head("02", "Log explorer",
            f'<b>{ctx["total_logs"]:,}</b> lines from <b>{logs["service"].nunique()}</b> services, bucketed into '
            f'<b>{len(metrics)}</b> five-minute windows. Peak error rate was <b>{ctx["peak_rate"]:.1f}%</b>.')

if metrics.empty:
    K.note("metrics_5min.csv is missing. Run <code>python p1_data/ingest.py</code> first.")
    st.stop()
if not ctx["anoms_live"]:
    K.fallback_note("anomalies.json", "anomaly markers come from a rolling z-score on metrics_5min.csv.")

mb = metrics.copy()
mb["bucket_s"] = mb["time_bucket"].dt.strftime("%Y-%m-%d %H:%M")
# Buckets are sparse (days-long gaps), so plot them as evenly spaced categories.
mb["xl"] = mb["time_bucket"].dt.strftime("%d %b %H:%M")

K.h2("Traffic and error rate", "Bars are log volume, the line is error rate, diamonds are anomaly windows.")
fig = go.Figure()
fig.add_trace(go.Bar(
    x=mb["xl"], y=mb["total_logs"], name="Logs", marker=dict(color=C["bar"]),
    customdata=np.stack([mb["bucket_s"], mb["error_count"]], axis=-1),
    hovertemplate="<b>%{customdata[0]}</b><br>%{y:,} logs · %{customdata[1]:,} errors<extra></extra>",
))
fig.add_trace(go.Scatter(
    x=mb["xl"], y=mb["error_rate"] * 100, name="Error rate", yaxis="y2", mode="lines",
    line=dict(color=C["accent"], width=1.8), hovertemplate="%{x}<br>error rate %{y:.2f}%<extra></extra>",
))
if anoms:
    ad = pd.DataFrame(anoms)
    ad["t"] = pd.to_datetime(ad["time_bucket"])
    ad = ad.merge(mb[["time_bucket", "error_rate", "xl"]], left_on="t", right_on="time_bucket", how="inner")
    ad["svc"] = ad["affected_services"].apply(lambda s: ", ".join(s) or "—")
    fig.add_trace(go.Scatter(
        x=ad["xl"], y=ad["error_rate"] * 100, name="Anomaly", yaxis="y2", mode="markers",
        marker=dict(symbol="diamond", size=11, color=C["red"], line=dict(color=C["card"], width=1)),
        customdata=np.stack([ad["severity_score"], ad["svc"]], axis=-1),
        hovertemplate="<b>Anomaly</b> · %{x}<br>severity %{customdata[0]:.1f}<br>%{customdata[1]}<extra></extra>",
    ))
K.base_layout(
    fig, height=380, bargap=0.25,
    xaxis=dict(type="category", showgrid=False, linecolor=C["line"], tickangle=0, tickfont=dict(size=11),
               tickvals=list(mb["xl"].iloc[::max(1, len(mb) // 6)])),
    yaxis=dict(title=dict(text="logs", font=dict(size=11)), gridcolor=C["line_soft"], zeroline=False),
    yaxis2=dict(title=dict(text="error rate %", font=dict(size=11)), overlaying="y", side="right",
                showgrid=False, zeroline=False, rangemode="tozero"),
)
st.plotly_chart(fig, width="stretch", key=f"traffic_{ctx['ds']}",
                config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})

K.h2("Inside one window", "Anomaly windows are listed first, then the rest by error count.")
anom_ts = {pd.to_datetime(a["time_bucket"]): a for a in anoms}
opts = sorted(anom_ts, key=lambda t: -anom_ts[t]["severity_score"]) + \
    [t for t in mb.sort_values("error_count", ascending=False)["time_bucket"] if t not in anom_ts]


def _fmt(t: pd.Timestamp) -> str:
    if t in anom_ts:
        return f"{t:%d %b %H:%M} · anomaly {anom_ts[t]['severity_score']:.0f}"
    return f"{t:%d %b %H:%M} · {int(mb.loc[mb['time_bucket'] == t, 'error_count'].iloc[0])} errors"


d1, d2 = st.columns([1, 2.3], gap="large")
with d1:
    picked = st.selectbox("Window", opts, format_func=_fmt, key=f"win_{ctx['ds']}")
    win = logs[logs["bucket"] == picked]
    K.facts([("Logs", f"{len(win):,}", False), ("Errors", f'{int(win["is_error"].sum()):,}', False),
             ("Services", str(win["service"].nunique()), False)])
    if not win.empty:
        sv = win.groupby("service")["is_error"].agg(["count", "sum"]).sort_values(["sum", "count"], ascending=False).head(5)
        st.markdown(
            '<div class="rows" style="margin-top:18px">' + "".join(
                f'<div class="row"><span class="n" title="{K.esc(s)}">{K.esc(s)}</span>'
                f'<span class="m">{int(r["count"]):,}</span>'
                f'<span class="k" style="color:{C["red"] if r["sum"] else C["faint"]}">{int(r["sum"])} err</span></div>'
                for s, r in sv.iterrows()) + "</div>",
            unsafe_allow_html=True,
        )
with d2:
    show = win.sort_values(["is_error", "ts"], ascending=[False, True]).head(300)
    st.dataframe(show[["timestamp", "service", "level", "raw_message"]], width="stretch", height=360, hide_index=True)

K.h2("Search all lines", "Filter by service and level, or search the message text.")
f1, f2, f3 = st.columns([1.3, 1, 1.6])
with f1:
    svc_pick = st.multiselect("Service", sorted(logs["service"].dropna().unique()), key=f"svc_{ctx['ds']}")
with f2:
    lvl_pick = st.multiselect("Level", sorted(logs["level"].dropna().unique()), key=f"lvl_{ctx['ds']}")
with f3:
    text = st.text_input("Message contains", key=f"txt_{ctx['ds']}", placeholder="e.g. timeout, ciod, instance id")
res = logs
if svc_pick:
    res = res[res["service"].isin(svc_pick)]
if lvl_pick:
    res = res[res["level"].isin(lvl_pick)]
if text.strip():
    res = res[res["raw_message"].str.contains(text.strip(), case=False, regex=False)]
K.note(f"{len(res):,} matching lines · showing the first 500")
st.dataframe(res.sort_values("ts").head(500)[["timestamp", "service", "level", "raw_message"]],
             width="stretch", height=340, hide_index=True)
