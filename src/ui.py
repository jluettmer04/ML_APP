"""Shared native Streamlit layout and a small, central CSS layer."""
import streamlit as st
from src.workflow import STEPS, BY_KEY


def reset_upload_widgets(replace_uploader=False):
    for key in ("column_editor", "editor_signature", "reviewed", "parse_signature", "separator", "encoding", "decimal", "sheet", "missing_tokens"):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith("date_order_"):
            st.session_state.pop(key, None)
    if replace_uploader:
        st.session_state.uploader_version = st.session_state.get("uploader_version", 0) + 1


def theme():
    surface = st.get_option("theme.secondaryBackgroundColor")
    border = st.get_option("theme.borderColor")
    st.html("""<style>
    .stMainBlockContainer {padding-top: 4.2rem; max-width: 1180px;}
    [data-testid="stMetric"] {background: SURFACE; border: 1px solid BORDER; border-radius: 12px; padding: .65rem 1rem;}
    [data-testid="stMetricValue"] {font-size: 1.8rem;}
    .st-key-state_card, .st-key-file_bar, .st-key-insight, [class*="st-key-use_case_"], [class*="st-key-workflow_card_"] {background: SURFACE; border-radius: 12px; box-shadow: 0 2px 8px rgba(11,31,58,.035);}
    .st-key-insight {border-left: 3px solid PRIMARY;}
    .st-key-home_hero h1 {font-size: 2.5rem;}
    .st-key-use_cases, .st-key-workflow_cards {margin-top: .5rem;}
    .st-key-workflow_cards h3 {font-size: 1.1rem; padding-top: 0;}
    .st-key-workflow_cards ul {padding-left: 1.2rem;}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .15rem;}
    [data-testid="stSidebar"] h2 {font-size: 1.35rem; padding-top: 0;}
    [data-testid="stSidebar"] h3 {font-size: .72rem; text-transform: uppercase; letter-spacing: .12em; margin: .35rem 0 0; padding: .35rem 0;}
    [data-testid="stSidebar"] hr {margin: .5rem 0;}
    [data-testid="stSidebarUserContent"] {padding-top: 1.2rem; padding-bottom: 1rem;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {font-size: .85rem;}
    .stAppDeployButton {display:none;}
    @media (max-width: 1000px) {
      .st-key-use_cases [data-testid="stHorizontalBlock"], .st-key-kpis [data-testid="stHorizontalBlock"], .st-key-workflow_cards [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
      .st-key-use_cases [data-testid="stColumn"], .st-key-kpis [data-testid="stColumn"], .st-key-workflow_cards [data-testid="stColumn"] {flex: 1 1 calc(50% - 1rem); min-width: 0;}
      .st-key-home_hero h1 {font-size: 2rem;}
    }
    </style>""".replace("SURFACE", surface).replace("BORDER", border).replace("PRIMARY", st.get_option("theme.primaryColor")))


def header(title, sentence, step=None):
    st.caption("FINSIGHT / OVERVIEW" if step is None else f"DATA TO DECISION / STEP {step:02d} OF 11")
    st.title(title)
    if sentence:
        st.write(sentence)


def explain(text):
    with st.expander("What happens here and why", icon=":material/menu_book:"):
        st.write(text)


def insight(text):
    with st.container(border=True, key="insight"):
        st.markdown("**What this means for your decision**")
        st.write(text)


def metrics(items):
    with st.container(key="kpis"):
        for start in range(0, len(items), 4):
            columns = st.columns(min(4, len(items) - start))
            for column, (label, value) in zip(columns, items[start:start+4]):
                column.metric(label, value)


def sidebar(pages, active):
    wf = st.session_state.wf
    with st.sidebar:
        st.markdown("## :material/account_balance: FinSight")
        st.caption("ML decision support for finance")
        st.page_link(pages["home"], label="Home", icon=":material/home:")
        st.progress(len(wf.completed) / len(STEPS), text=f"{len(wf.completed)} of 11 steps complete")
        for group in ("Data", "Model", "Decide", "Report"):
            st.caption(group.upper())
            for i, step in enumerate(STEPS, start=1):
                if step.group != group:
                    continue
                locked = not wf.is_unlocked(step.key)
                icon = "check_circle" if wf.is_complete(step.key) else "lock" if locked else step.icon
                st.page_link(pages[step.key], label=f"{i:02d}  {step.title}", icon=f":material/{icon}:",
                             disabled=locked, help="Complete the previous step to unlock this page." if locked else None)
        st.divider()
        if wf.file_meta:
            st.caption("CURRENT DATASET")
            st.text(wf.file_meta["name"])
            st.caption(f"{wf.file_meta['rows']:,} rows × {wf.file_meta['columns']:,} columns · Confirmed")
        elif wf.source:
            st.caption("DATASET AWAITING CONFIRMATION")
            st.text(wf.source["name"])
        else:
            st.caption("No dataset yet · Start with Upload")
        with st.expander("Ask FinSight", icon=":material/help_outline:"):
            st.caption("Workflow guidance · Offline")
            st.write("Start with Upload to review a dataset. Each confirmed step opens the next. The conversational assistant will be added in a later phase.")
        st.caption("Educational decision-support tool. Not for automated credit decisions.")


def placeholder(key):
    wf = st.session_state.wf
    step = BY_KEY[key]
    number = next(i for i, s in enumerate(STEPS, 1) if s.key == key)
    header(step.title, step.description, number)
    if not wf.is_unlocked(key):
        previous = wf.first_incomplete()
        with st.container(border=True, key="state_card"):
            st.subheader(":material/lock: Complete the previous steps first")
            st.write(f"Your next step is **{BY_KEY[previous].title}**. Complete it to move forward in the workflow.")
            st.caption("Your analysis follows one sequence so every decision has the evidence it needs.")
        if st.button(f"Go to {BY_KEY[previous].title}", type="primary", icon=":material/arrow_back:"):
            st.switch_page(st.session_state.pages[previous])
        return
    explain(f"This step will produce: {step.outcome.lower()}. It follows the earlier confirmed steps. It is part of the planned workflow and is not implemented in this release.")
    with st.container(border=True, key="state_card"):
        st.subheader(":material/construction: Ready for the next build")
        st.write(f"Your dataset is confirmed. {step.title} will be built in a later phase.")
        st.caption(f"Planned result: {step.outcome}.")
    st.button(f"Complete {step.title.lower()}", type="primary", disabled=True,
              help="This workflow step has not been implemented yet.")
