from pathlib import Path
import streamlit as st
BASE_DIR=Path(__file__).resolve().parent
from src.state import WorkflowState
from src.workflow import STEPS
from src import ui
from src.agent_ui import agent_open, panel

st.set_page_config(page_title="FinSight | Financial analysis", page_icon=":material/account_balance:", layout="wide", initial_sidebar_state=270)
if "wf" not in st.session_state:
    st.session_state.wf = WorkflowState()
ui.theme()
filenames = ["01_upload", "02_inspect", "03_explore", "04_problem", "05_prepare", "06_train", "07_compare", "08_test", "09_decide", "10_predict", "11_report"]
pages = {"home": st.Page(str(BASE_DIR/"app_pages/00_home.py"), title="Home", icon=":material/home:", default=True)}
groups = {"": [pages["home"]]}
for step, filename in zip(STEPS, filenames):
    page = st.Page(str(BASE_DIR/f"app_pages/{filename}.py"), title=step.title, icon=f":material/{step.icon}:", url_path=step.key)
    pages[step.key] = page
    groups.setdefault(step.group, []).append(page)
st.session_state.pages = pages
selected = st.navigation(groups, position="hidden")
if agent_open(selected.url_path):
    # The task is on the left, the assistant always stays on the right.
    page_area, agent_area = st.columns([2.5, 1], gap="medium")
    with page_area: selected.run()
    with agent_area: panel(selected.url_path)
else:
    selected.run()
ui.sidebar(pages, selected.url_path)
ui.pending_changes()
