import streamlit as st
from src import ui
from src.agent_ui import column_guide, request, current, proposal, accept, PLAN_REQUEST, TASK_WORDS
from src.problem import TASKS, validate_problem
from src.tools import levels, roles, label_text

wf = st.session_state.wf


def ask_plan():
    """The agent fills in the plan. Nothing counts until the user confirms it at the bottom."""
    goal = wf.problem_goal.strip()
    ask = ' Goal: ' + goal if goal else ' The user has no goal yet. Choose the most useful question this data can answer for a financial analyst and propose it with the action problem.'
    answer = request(wf, 'define', PLAN_REQUEST['define'] + ask, chat=False)
    plan = answer.get('plan')
    if plan and plan['action'] == 'problem' and not answer.get('validation_errors'):
        try: accept(wf, 'define', answer)
        except ValueError: pass
    st.rerun()


def waiting():
    """A suggestion from the help panel that the user has not accepted yet."""
    plan = (current(wf, 'define') or {}).get('plan')
    return bool(plan and plan['action'] == 'problem')


def save_goal(value):
    wf.set_goal(value); st.session_state.define_ask = True


def edit(field, key):
    value = st.session_state[key]
    changes = {'task': value, 'target': None, 'event': None, 'leakage': []} if field == 'task' else ({'target': value, 'event': None, 'leakage': []} if field == 'target' else {field: value})
    st.session_state['agent_manual_define'] = True
    if any(wf.problem_draft.get(k) != v for k, v in changes.items()): ui.apply_change('define', lambda: wf.update_problem_draft(**changes))


def select(label, field, options, names=None):
    key = 'problem_manual_' + field
    value = wf.problem_draft.get(field, options[0]); value = value if value in options else options[0]
    st.session_state[key] = value
    return st.selectbox(label, options, key=key, format_func=lambda v: 'Choose a column' if v is None else (names or {}).get(v, str(v)), on_change=edit, args=(field, key))


def fields():
    task = select('What should the analysis do?', 'task', TASKS, TASK_WORDS)
    target = event = None
    if task != 'Clustering':
        target = select('Which column should be predicted?', 'target', [None] + [c for c in wf.analysis_df if roles(wf).get(c) not in ('Identifier', 'Ignore')])
        if target is not None:
            mapping = levels(wf, target)
            if task == 'Classification' and len(mapping) == 2:
                key = 'problem_manual_event'; value = wf.problem_draft.get('event'); st.session_state[key] = value if value in mapping else None
                event = st.selectbox('Which outcome do you want to catch?', [None] + list(mapping), format_func=lambda t: 'Choose the outcome' if t is None else label_text(mapping[t]), key=key, on_change=edit, args=('event', key))
    available = [c for c in wf.analysis_df if c != target]
    key = 'problem_manual_leakage'; st.session_state[key] = [c for c in wf.problem_draft.get('leakage', []) if c in available]
    leakage = st.multiselect('Columns you would not know yet at decision time', available, key=key, on_change=edit, args=('leakage', key), help='For example the result of a collection process when predicting a default. They will be left out of the model.')
    return {'task': task, 'target': target, 'event': event, 'leakage': leakage}


def confirm(proposed):
    errors = validate_problem(wf, proposed)
    if wf.problem_draft:
        for error in errors: st.warning(error)
    hint = 'Complete the plan first.' if wf.problem_draft else 'Accept the suggestion first.' if waiting() else 'Type a goal or click Suggest a plan.'
    if ui.next_button('define', 'Confirm and continue', disabled=bool(errors), hint=hint):
        if not wf.problem_goal.strip(): wf.problem_goal = TASK_WORDS[proposed['task']] + (f": {proposed['target']}" if proposed['target'] else '')
        if wf.problem and any(wf.problem.get(k) != v for k, v in proposed.items()):
            if not ui.apply_change('define', lambda: wf.confirm_problem(proposed)): return
        else: wf.confirm_problem(proposed)
        st.switch_page(st.session_state.pages['prepare'])


def render():
    if not wf.is_unlocked('define'):
        ui.placeholder('define'); return
    answer = current(wf, 'define')
    ui.header('What do you want to find out?', 'Check the plan below, then confirm it.' if wf.problem_draft else 'Check the suggestion below, then accept it.' if waiting() else 'Type your goal and press Enter, or click Suggest a plan if you are not sure.', 4)
    column_guide(wf)
    if 'problem_goal_widget' not in st.session_state: st.session_state.problem_goal_widget = wf.problem_goal
    with st.form('goal_form', border=False):
        left, right = st.columns([3.4, 1.2], vertical_alignment='bottom')
        goal = left.text_input('Your goal', key='problem_goal_widget', placeholder='For example: Which customers are likely to miss a payment?', max_chars=1000)
        sent = right.form_submit_button('Suggest a plan' if not wf.problem_draft else 'Suggest again', key='agent_plan_define', icon=':material/auto_awesome:', type='secondary' if wf.problem_draft else 'primary', width='stretch')
    if sent:
        goal = goal.strip()
        if goal == wf.problem_goal: st.session_state.define_ask = True
        else: ui.apply_change('define', lambda: save_goal(goal))
    if st.session_state.pop('define_ask', False): ask_plan()
    proposal(wf, 'define')
    failed = bool(answer and (answer.get('notice') or answer.get('validation_errors')))
    with st.expander('Change the plan yourself', icon=':material/edit:', expanded=bool(st.session_state.get('agent_manual_define') or failed)):
        proposed = fields()
    confirm(proposed)


render()
