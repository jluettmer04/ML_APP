import streamlit as st
from src import ui
from src.sample import sample_bytes
from src.workflow import STEPS

wf = st.session_state.wf
with st.container(key="home_hero"):
    ui.header("Financial analysis, step by step.", "Turn your spreadsheet into a clear financial decision. The AI assistant guides you, Python does the math, and you decide.")
with st.container(horizontal=True):
    if st.button("Start with my data", type="primary", icon=":material/arrow_forward:"):
        st.switch_page(st.session_state.pages["upload"])
    if st.button("Try with sample data", icon=":material/science:"):
        if ui.apply_change('upload',lambda:(wf.set_source('synthetic_finance.csv',sample_bytes()),ui.reset_upload_widgets())):
            st.switch_page(st.session_state.pages['upload'])
with st.container(key="use_cases"):
    for index, (col, icon, question, detail) in enumerate(zip(st.columns(3), ["shield", "payments", "groups"],
        ["Will this customer default?", "What number can we expect?", "Which customers are alike?"],
        ["Predict a yes or no outcome and see what drives the risk.", "Estimate a price, sales or a rate such as unemployment.", "Find groups of similar customers or similar periods."])):
        with col.container(border=True, key=f"use_case_{index}"):
            st.markdown(f":material/{icon}: **{question}**")
            st.write(detail)
st.subheader("Your analysis workflow")
with st.container(key="workflow_cards"):
    for col, group, icon in zip(st.columns(4), ["Data", "Model", "Decide", "Report"], ["database", "model_training", "balance", "description"]):
        with col.container(border=True, height=190, key=f"workflow_card_{group}"):
            st.markdown(f"### :material/{icon}: {group}")
            st.markdown("\n".join(f"{n}. {step.title}" for n, step in enumerate(STEPS, 1) if step.group == group))
