import streamlit as st
from src import ui
from src.agent_ui import request, current, proposal, panel, text, PLAN_REQUEST, TASK_WORDS
from src.problem import TASKS, validate_problem
from src.tools import levels, roles, label_text

wf = st.session_state.wf


def goal_change():
    value = st.session_state.problem_goal_widget
    if value != wf.problem_goal: ui.apply_change('define', lambda: wf.set_goal(value))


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
    if not wf.problem_goal.strip(): errors.insert(0, 'Describe your goal before confirming.')
    if wf.problem_draft:
        for error in errors: st.warning(error)
        if not errors:
            event = levels(wf, proposed['target']).get(proposed['event']) if proposed['target'] else None
            parts = [TASK_WORDS[proposed['task']]] + ([f"column {proposed['target']}"] if proposed['target'] else []) + ([f'outcome {label_text(event)}'] if event is not None else [])
            st.markdown('**Your plan:** ' + text(' · '.join(parts)))
    if wf.is_complete('define'): st.success('Problem confirmed. You can continue to Prepare.', icon=':material/check_circle:')
    if st.button('Confirm problem and continue', type='primary', icon=':material/arrow_forward:', disabled=bool(errors)):
        if wf.problem and any(wf.problem.get(k) != v for k, v in proposed.items()):
            if not ui.apply_change('define', lambda: wf.confirm_problem(proposed)): return
        else: wf.confirm_problem(proposed)
        st.switch_page(st.session_state.pages['prepare'])


def render():
    if not wf.is_unlocked('define'):
        ui.placeholder('define'); return
    ui.header('What decision should this analysis support?', 'Say what you want to find out. FinSight suggests a plan, and you decide.', 4)
    if 'problem_goal_widget' not in st.session_state: st.session_state.problem_goal_widget = wf.problem_goal
    st.text_area('Your goal', key='problem_goal_widget', on_change=goal_change, placeholder='For example: Which customers are likely to miss a payment?', height=80, max_chars=1000)
    answer = current(wf, 'define')
    if st.button('Suggest a plan' if not answer else 'Suggest again', key='agent_plan_define', icon=':material/auto_awesome:', type='secondary' if wf.problem_draft or answer else 'primary'):
        if not wf.problem_goal.strip(): st.info('Write your goal in one sentence first.')
        else:
            request(wf, 'define', PLAN_REQUEST['define'] + ' Goal: ' + wf.problem_goal, chat=False); st.rerun()
    proposal(wf, 'define')
    failed = bool(answer and (answer.get('notice') or answer.get('validation_errors')))
    with st.expander('Change the plan yourself', expanded=bool(st.session_state.get('agent_manual_define') or failed)):
        proposed = fields()
    confirm(proposed)
    panel('define')


render()
