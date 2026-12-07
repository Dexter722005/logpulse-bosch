"""07 · Ask the logs: natural-language questions over the selected dataset."""

import pandas as pd
import streamlit as st

import core as K

ctx = K.context(st.session_state.get("dataset") or "OpenStack")
ds, ds_label, logs = ctx["ds"], ctx["ds_label"], ctx["logs"]

K.page_head("07", "Ask the logs",
            f'Questions are answered from all <b>{len(logs):,}</b> {K.esc(ds_label)} log lines and the pipeline outputs, '
            + ("by the P4 agents." if K.agents_ready() else "by a local keyword search until the P4 agents are merged."))

hist_key = f"chat_{ds}"
st.session_state.setdefault(hist_key, [])

quick = ["What's with your logs?", "Which service is the root cause?", "How much time until failure?"]
qc = st.columns([1, 1, 1, 0.5])
pending = None
for col, q in zip(qc, quick):
    if col.button(q, key=f"q_{ds}_{q}", width="stretch"):
        pending = q
if qc[-1].button("Clear", key=f"clear_{ds}", width="stretch"):
    st.session_state[hist_key] = []
    st.rerun()

chat_box = st.container()
example = "ciod socket errors" if ds == "bgl" else "instance spawn errors"
typed = st.chat_input(f"Ask about {ds_label} logs, e.g. '{example}' or 'what happened to {ctx['at_risk']}'")
question = typed or pending

if not st.session_state[hist_key] and not question:
    chat_box.markdown(
        '<div class="note" style="padding:30px 0">No questions yet. Pick one above or type your own below. '
        'Service names, error phrases and instance ids all work.</div>',
        unsafe_allow_html=True,
    )

if question:
    st.session_state[hist_key].append({"role": "user", "content": question})
    with st.spinner("Searching logs…"):
        st.session_state[hist_key].append(
            K.ask(question, ds, ds_label, ctx["data"], logs, ctx["anoms_all"], ctx["rca"]))

for msg in st.session_state[hist_key]:
    avatar = ":material/person:" if msg["role"] == "user" else ":material/insights:"
    with chat_box.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("table"):
            st.dataframe(pd.DataFrame(msg["table"]), width="stretch", hide_index=True,
                         height=min(320, 38 + 35 * len(msg["table"])))
        if msg.get("source"):
            st.caption(msg["source"])
