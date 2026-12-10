from pathlib import Path
import streamlit as st
BASE_DIR=Path(__file__).resolve().parent
from src.state import WorkflowState
from src.workflow import STEPS
from src import ui

st.set_page_config(page_title="FinSight | Financial analysis", page_icon=":material/account_balance:", layout="wide")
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
selected.run()
ui.sidebar(pages, selected.url_path)
from src.agent_ui import workspace_answer
workspace_answer(selected.url_path or 'home')

ui.pending_changes()
