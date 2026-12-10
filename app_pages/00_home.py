import streamlit as st
from src import ui
from src.sample import sample_bytes

wf = st.session_state.wf
with st.container(key="home_hero"):
    ui.header("From spreadsheet to lending decision, explained.", "A guided analysis workspace for financial analysts, from the first data check to an informed decision.")
st.write("Understand your data. Compare approaches with clear explanations. Keep the evidence behind each decision in view.")
with st.container(horizontal=True):
    if st.button("Start with my data", type="primary", icon=":material/arrow_forward:"):
        st.switch_page(st.session_state.pages["upload"])
    if st.button("Try with sample data", icon=":material/science:"):
        wf.set_source("synthetic_finance.csv", sample_bytes())
        ui.reset_upload_widgets(replace_uploader=True)
        st.switch_page(st.session_state.pages["upload"])
st.caption("Only Upload is available in this release. The generated sample contains no real customer records.")
with st.container(key="use_cases"):
    columns = st.columns(4)
for index, (col, (icon, title, text)) in enumerate(zip(columns, [
    ("shield", "Predict an outcome", "Identify patterns associated with credit risk."),
    ("payments", "Estimate a value", "Explore financial outcome prediction."),
    ("groups", "Group customers", "Find customers with similar characteristics."),
    ("person_search", "Score new cases", "Bring evidence to a manual review."),
])):
    with col.container(border=True, key=f"use_case_{index}"):
        st.markdown(f":material/{icon}: **{title}**")
        st.write(text)
st.subheader("One clear path through your analysis")
st.write("Upload → Inspect → Explore → Define problem → Prepare → Train & tune → Compare & choose → Final test → Decide cutoff → Predict new customers → Report")
ui.insight("Start by checking your spreadsheet. Confirm the dataset in Upload to open Inspect. Your outcome and model choices come later, with you in control at each step.")
