"""Shared native Streamlit layout and a small, central CSS layer."""
from contextlib import contextmanager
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
    .stMainBlockContainer {padding: 4.2rem 2.5rem 3rem; max-width: 1500px;}
    .stMainBlockContainer h1 {font-size: 2.1rem; padding: 0 0 .6rem;}
    .stMainBlockContainer h2, .stMainBlockContainer h3 {font-size: 1.25rem; padding-top: .75rem;}
    [data-testid="stMetric"] {background: SURFACE; border: 1px solid BORDER; border-radius: 12px; padding: .65rem 1rem;}
    [data-testid="stMetricValue"] {font-size: 1.6rem;}
    [data-testid="stMetricLabel"] p {white-space: normal;}
    [data-testid="stPlotlyChart"] {background: SURFACE; border: 1px solid BORDER; border-radius: 12px; overflow: hidden;}
    [data-testid="stExpander"] details {background: SURFACE;}
    .stMainBlockContainer button[kind="primary"], .stMainBlockContainer button[kind="primaryFormSubmit"] {padding: .6rem 1.4rem; font-weight: 600;}
    .st-key-state_card, .st-key-file_bar, .st-key-insight, .st-key-result_card, .st-key-findings_card, .st-key-agent_proposal, [class*="st-key-use_case_"], [class*="st-key-workflow_card_"], [class*="st-key-check_card_"] {background: SURFACE; border-radius: 12px; box-shadow: 0 2px 8px rgba(11,31,58,.05);}
    .st-key-insight, .st-key-agent_proposal, .st-key-result_card {border-left: 4px solid PRIMARY;}
    .st-key-result_card {padding: 1.5rem;}
    .st-key-result_card h3 {font-size: 1.35rem; padding: 0;}
    [class*="st-key-check_card_"] {border-left: 4px solid #B7791F;}
    /* The one dark element on the page: what to do now. */
    .st-key-task {background: #0B1F3A; border-radius: 12px; padding: .9rem 1.2rem; margin-bottom: .5rem;}
    .st-key-task p {color: #FFFFFF; font-size: 1.05rem; line-height: 1.4;}
    .st-key-home_hero h1 {font-size: 2.5rem;}
    .st-key-use_cases, .st-key-workflow_cards {margin-top: .5rem;}
    .st-key-workflow_cards h3 {font-size: 1.1rem; padding-top: 0;}
    .st-key-workflow_cards ul, .st-key-workflow_cards ol {padding-left: 1.2rem;}
    [data-testid="stSidebarUserContent"] {padding-top: 0; padding-bottom: 1.5rem;}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0;}
    [data-testid="stSidebar"] h2 {font-size: 1.4rem; padding: 0;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {font-size: .9rem;}
    [data-testid="stSidebar"] [data-testid="stPageLink"] a {padding: .32rem .6rem; border-radius: 8px;}
    [data-testid="stSidebar"] [data-testid="stPageLink"] a[disabled] *, [data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-disabled="true"] * {color: #8FA3B8 !important;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {margin-bottom: 0;}
    .st-key-nav_brand {gap: .3rem !important;}
    .st-key-nav_progress {margin: 1.1rem 0 0;}
    .st-key-nav_progress p {color: #B8C7D6; margin-bottom: .4rem;}
    .st-key-nav_home {margin-top: 1rem;}
    [class*="st-key-nav_group_"] {margin-top: 1.1rem;}
    [class*="st-key-nav_group_"] [data-testid="stCaptionContainer"] {margin: 0 0 .3rem .6rem;}
    [class*="st-key-nav_group_"] [data-testid="stCaptionContainer"] p {font-size: .72rem !important; font-weight: 600; letter-spacing: .1em;}
    .st-key-nav_dataset {margin-top: 1.4rem; padding: 1rem .6rem 0; border-top: 1px solid #28425C; gap: .35rem !important;}
    /* The way forward is always at the bottom of the screen. */
    [data-testid="stLayoutWrapper"]:has(> .st-key-page_nav) {position: sticky; bottom: 0; z-index: 20; margin-top: .75rem;}
    .st-key-page_nav {background: #EEF2F7; border-top: 1px solid BORDER; padding: .8rem 0;}
    .st-key-page_nav_row [data-testid="stCaptionContainer"] {text-align: right; flex: 1;}
    @media (max-width: 1100px) {[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > .st-key-agent_panel) {flex-wrap: wrap;} [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > .st-key-agent_panel) > [data-testid="stColumn"] {min-width: 100%;}}
    /* The assistant has its own color, so it never competes with the task. */
    .st-key-agent_panel {background: #DFEDEB; border: 1px solid #C2DCD8; border-radius: 12px; max-height: calc(100vh - 5.5rem); overflow-y: auto; gap: .75rem;}
    @media (min-width: 641px) {[data-testid="stLayoutWrapper"]:has(> .st-key-agent_panel) {position: sticky; top: 4.2rem;}}
    @media (max-width: 640px) {.stMainBlockContainer {padding: 4rem 1rem 2rem;} .st-key-agent_panel {max-height: none;}}
    .st-key-agent_ideas {gap: .4rem;}
    .st-key-agent_ideas button {justify-content: flex-start; text-align: left; border: 1px solid #C2DCD8; border-radius: 10px; padding: .45rem .8rem; background: SURFACE;}
    .st-key-agent_ideas button:hover {border-color: PRIMARY; color: PRIMARY;}
    .st-key-agent_ideas button > div {justify-content: flex-start;}
    .st-key-agent_ideas button p {font-size: .9rem; text-align: left;}
    .st-key-agent_panel [data-testid="stChatMessage"] {padding: .6rem; background: SURFACE; border-radius: 10px;}
    .st-key-agent_panel [data-testid="stChatMessage"] p {font-size: .95rem;}
    .stAppDeployButton {display:none;}
    @media (max-width: 1000px) {
      .st-key-use_cases [data-testid="stHorizontalBlock"], .st-key-kpis [data-testid="stHorizontalBlock"], .st-key-workflow_cards [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
      .st-key-use_cases [data-testid="stColumn"], .st-key-kpis [data-testid="stColumn"], .st-key-workflow_cards [data-testid="stColumn"] {flex: 1 1 calc(50% - 1rem); min-width: 0;}
      .st-key-home_hero h1 {font-size: 2rem;}
    }
    </style>""".replace("SURFACE", surface).replace("BORDER", border).replace("PRIMARY", st.get_option("theme.primaryColor")))


def header(title, sentence, step=None):
    if step: st.caption(f"STEP {step} OF {len(STEPS)}")
    st.title(title)
    if sentence and step:
        with st.container(key="task"): st.markdown(f"**Your task:** {sentence}")
    elif sentence: st.write(sentence)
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
        with st.container(key="nav_brand"):
            st.markdown("## :material/account_balance: FinSight")
            st.caption("ML decision support for finance")
        with st.container(key="nav_progress"):
            st.progress(len(wf.completed) / len(STEPS), text=f"{len(wf.completed)} of {len(STEPS)} steps complete")
        with st.container(key="nav_home"): st.page_link(pages["home"], label="Home", icon=":material/home:")
        for group in ("Data", "Model", "Decide", "Report"):
            with st.container(key=f"nav_group_{group}"):
                st.caption(group.upper())
                for i, step in enumerate(STEPS, start=1):
                    if step.group != group:
                        continue
                    locked = not wf.is_unlocked(step.key)
                    icon = "check_circle" if wf.is_complete(step.key) else "lock" if locked else step.icon
                    st.page_link(pages[step.key], label=f"{i}  {step.title}", icon=f":material/{icon}:",
                                 disabled=locked, help="Complete the previous step to unlock this page." if locked else None)
        with st.container(key="nav_dataset"):
            if wf.file_meta:
                st.text(wf.file_meta["name"])
                if wf.split_indices is not None:
                    st.caption(f"{len(wf.split_indices['train']):,} rows, no test needed" if wf.split_indices['strategy']=='Clustering' else f"{len(wf.split_indices['train']):,} training rows, test rows locked")
                else: st.caption(f"{wf.file_meta['rows']:,} rows, {wf.file_meta['columns']:,} columns")
            elif wf.source:
                st.text(wf.source["name"])
                st.caption("Not confirmed yet")
            else:
                st.caption("No dataset yet")
            st.caption("For learning only. Not for real credit decisions.")


@contextmanager
def nav_bar(step):
    """One bar at the bottom of every page: back on the left, the next action on the right."""
    keys = [s.key for s in STEPS]; position = keys.index(step)
    with st.container(key="page_nav"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", key="page_nav_row"):
            back = st.button("Back", icon=":material/arrow_back:", key="page_back")
            yield
    if back: st.switch_page(st.session_state.pages[keys[position - 1] if position else "home"])


def next_button(step, label="Continue", disabled=False, hint="", icon=":material/arrow_forward:", kind="primary"):
    """The only way forward, always in the same place. A disabled button says what is missing."""
    with nav_bar(step):
        if disabled and hint: st.caption(hint)
        clicked = st.button(label, type=kind, icon=icon, disabled=disabled, key=f"page_next_{step}")
    return clicked


def placeholder(key):
    wf = st.session_state.wf
    step = BY_KEY[key]
    number = next(i for i, s in enumerate(STEPS, 1) if s.key == key)
    locked = not wf.is_unlocked(key)
    header(step.title, f'First finish {BY_KEY[wf.first_incomplete()].title}.' if locked else step.description, number)
    if locked:
        previous = wf.first_incomplete()
        with st.container(border=True, key="state_card"):
            st.subheader(":material/lock: Complete the previous steps first")
            st.write(f"Your next step is **{BY_KEY[previous].title}**. Complete it to move forward in the workflow.")
            st.caption("Your analysis follows one sequence so every decision has the evidence it needs.")
        if next_button(key, f"Go to {BY_KEY[previous].title}"):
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
