"""03 · Anomalies: early warning signals with their evidence."""

from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core as K

C = K.C
ctx = K.context(st.session_state.get("dataset") or "OpenStack")
anoms_all = ctx["anoms_all"]

if anoms_all:
    worst = max(anoms_all, key=lambda a: a["severity_score"])
    lede = (f'<b>{len(anoms_all)}</b> windows broke from the normal error baseline. The worst, at '
            f'<b>{pd.to_datetime(worst["time_bucket"]):%d %b %H:%M}</b>, scored <b>{worst["severity_score"]:.1f}</b> of 100.')
else:
    lede = "No window broke from the normal error baseline."
K.page_head("03", "Early warning signals", lede)
if not ctx["anoms_live"]:
    K.fallback_note("anomalies.json", "these windows come from a rolling z-score on metrics_5min.csv, without evidence logs.")

st.session_state.setdefault("min_sev", 0)
min_sev = st.slider("Show windows with severity of at least", 0, 100, step=5, key="min_sev")
anoms = sorted([a for a in anoms_all if a["severity_score"] >= min_sev], key=lambda a: -a["severity_score"])

chart, side = st.columns([2.4, 1], gap="large")
with chart:
    if anoms_all:
        ad = pd.DataFrame(anoms_all)
        ad["t"] = pd.to_datetime(ad["time_bucket"])
        ad = ad.sort_values("t")
        ad["band"], ad["col"] = zip(*ad["severity_score"].map(K.severity_band))
        ad["shown"] = ad["severity_score"] >= min_sev
        xs, ys = [], []
        for t, s in zip(ad["t"], ad["severity_score"]):
            xs += [t, t, None]
            ys += [0, s, None]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C["line"], width=1.5),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=ad["t"], y=ad["severity_score"], mode="markers", showlegend=False,
            marker=dict(size=13, color=ad["col"], opacity=[1 if s else 0.25 for s in ad["shown"]],
                        line=dict(color=C["card"], width=1.5)),
            customdata=list(zip(ad["band"], ad["affected_services"].map(lambda s: ", ".join(s) or "—"))),
            hovertemplate="<b>%{x|%d %b %H:%M}</b><br>severity %{y:.1f} · %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
        ))
        fig.add_hline(y=min_sev, line=dict(color=C["accent"], width=1, dash="dot"),
                      annotation_text=f"filter ≥ {min_sev}", annotation_font=dict(size=11, color=C["accent"]),
                      annotation_position="top left")
        K.base_layout(fig, height=300, margin=dict(l=4, r=4, t=10, b=4),
                      yaxis=dict(range=[0, 105], title=dict(text="severity", font=dict(size=11)), gridcolor=C["line_soft"]),
                      xaxis=dict(showgrid=False, linecolor=C["line"]))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"lolli_{ctx['ds']}")
with side:
    bands = Counter(K.severity_band(a["severity_score"])[0] for a in anoms)
    svc = Counter(s for a in anoms for s in a.get("affected_services") or [])
    K.facts([("Shown", f"{len(anoms)} of {len(anoms_all)}", False)]
            + [(b, str(bands.get(b, 0)), False) for b in ("Critical", "High", "Medium", "Low")])
    if svc:
        st.markdown('<div class="muted" style="margin:16px 0 4px">Services hit</div>'
                    + "".join(f'<div class="row"><span class="n">{K.esc(s)}</span><span class="k">{n}×</span></div>'
                              for s, n in svc.most_common(4)), unsafe_allow_html=True)

K.h2("Signals and evidence", "Open a window to read why it was flagged and the exact log lines behind it.")
if not anoms:
    K.note("Nothing at this severity. Lower the filter above to see more.")
for a in anoms:
    band, _ = K.severity_band(a["severity_score"])
    svcs = ", ".join(a.get("affected_services") or []) or "unattributed"
    t = pd.to_datetime(a["time_bucket"])
    with st.expander(f"**{a['severity_score']:.1f}**  {band}  ·  {t:%d %b %Y %H:%M}  ·  {svcs}"):
        st.markdown(f'<div class="muted" style="margin-bottom:8px">{K.esc(a.get("reason", ""))}</div>', unsafe_allow_html=True)
        st.markdown("".join(f'<div class="log">{K.esc(l)}</div>' for l in a.get("evidence_logs") or [])
                    or '<div class="note">No evidence snippets attached.</div>', unsafe_allow_html=True)
