"""Shared native Streamlit layout and a small, central CSS layer."""
import streamlit as st
from src.workflow import STEPS, BY_KEY


def reset_upload_widgets(replace_uploader=False):
    for key in ("column_editor", "editor_signature", "reviewed", "parse_signature", "separator", "encoding", "decimal", "sheet", "missing_tokens", "header_row"):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith(("date_order_","number_order_")):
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
    .st-key-agent_panel, .st-key-agent_proposal {background: SURFACE; border-radius: 12px; box-shadow: 0 2px 8px rgba(11,31,58,.035);}
    .st-key-agent_proposal {border-left: 3px solid PRIMARY;}
    .st-key-agent_ideas {gap: .5rem; align-items: center;}
    .st-key-agent_ideas button[kind="tertiary"] {border: 1px solid BORDER; border-radius: 999px; padding: .3rem .9rem; background: SURFACE;}
    .st-key-agent_ideas button[kind="tertiary"]:hover {border-color: PRIMARY; color: PRIMARY;}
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
    from src.agent_ui import proposal_card
    proposal_card('home' if step is None else STEPS[step-1].key)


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
            if wf.split_indices is not None:
                st.caption(f"{len(wf.split_indices['train']):,} rows · Clustering (no test sample)" if wf.split_indices['strategy']=='Clustering' else f"{len(wf.split_indices['train']):,} training rows · Test rows locked")
            else: st.caption(f"{wf.file_meta['rows']:,} rows × {wf.file_meta['columns']:,} columns · Confirmed")
        elif wf.source:
            st.caption("DATASET AWAITING CONFIRMATION")
            st.text(wf.source["name"])
        else:
            st.caption("No dataset yet · Start with Upload")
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


def apply_change(step, action, message='This change resets later analysis work. Your reserved split and any later model results will be removed.'):
    """Defer an upstream mutation until the analyst has seen its consequence."""
    wf=st.session_state.wf
    index=next(i for i,s in enumerate(STEPS) if s.key==step)
    later=any(s.key in wf.completed for s in STEPS[index+1:]) or (wf.split_indices is not None and index<=4)
    if later:
        st.session_state.pending_workflow_change={'action':action,'message':message}
        return False
    action();return True


@st.dialog('Review the effect of this change')
def _change_dialog():
    pending=st.session_state.pending_workflow_change
    st.warning(pending['message'])
    st.write('Nothing has been reset yet. Continue to apply this change, or keep the current analysis.')
    yes,no=st.columns(2)
    if yes.button('Apply change and reset later work',type='primary'):
        pending['action']();st.session_state.pop('pending_workflow_change',None)
        _restore_widgets();st.rerun()
    if no.button('Keep current analysis'):
        st.session_state.pop('pending_workflow_change',None);_restore_widgets();st.rerun()


def _restore_widgets():
    reset_upload_widgets()
    for key in list(st.session_state):
        if key.startswith(('problem_manual_','agent_manual_','problem_goal_widget','prepare_','explore_','inspect_','replacement_file_')):
            st.session_state.pop(key,None)


def pending_changes():
    if st.session_state.get('pending_workflow_change'): _change_dialog()


def split_bar(train,test):
    import plotly.graph_objects as go
    total=train+test
    figure=go.Figure()
    for label,count,color in [('Training',train,'#0F766E'),('Test · locked',test,'#0B1F3A')]:
        if count:figure.add_trace(go.Bar(name=label,x=[count],y=['Rows'],orientation='h',marker_color=color,text=[f'{label}: {count:,} ({count/total:.0%})'],textposition='inside',hovertemplate='%{x:,} rows<extra>%{fullData.name}</extra>'))
    figure.update_layout(barmode='stack',height=115,margin=dict(l=0,r=0,t=0,b=0),showlegend=False,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',xaxis=dict(visible=False),yaxis=dict(visible=False),font=dict(color='white'))
    st.plotly_chart(figure,width='stretch',key='prepare_split_bar',config={'displayModeBar':False})
