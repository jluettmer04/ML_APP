import hashlib
import streamlit as st
from src import ui
from src.eda import audit, reviewed_frame

wf = st.session_state.wf

def change(key, widget):
    value=st.session_state[widget]
    old=wf.duplicate_decision if key=='duplicates' else wf.inspect_decisions.get(key,'Keep')
    if old!=value: ui.apply_change('inspect',lambda:wf.decide_inspect(key,value))

def render():
    if not wf.is_unlocked('inspect'):
        ui.placeholder('inspect'); return
    ui.header('Can I trust this data?', 'Review actual data issues and decide what to keep before exploring.', 2)
    st.caption('Nothing is filled in here. Missing values will be handled later inside the model pipeline, using training data only.')
    wf.seed_inspect_defaults()
    issues = audit(wf.analysis_df, wf.column_types)
    if not issues:
        st.success('No issues from these checks were found. You can continue to Explore.', icon=':material/check_circle:')
    for i, issue in enumerate(issues):
        with st.container(border=True):
            left, right = st.columns([4, 1.5])
            left.markdown(f"**{issue['kind']} · {issue['column'] or 'Whole table'}**")
            left.write(issue['found']); left.caption(issue['why'])
            left.caption(f"Recommended: {issue['recommendation'].lower()}. Your choice is applied only when you confirm this review.")
            key = 'inspect_' + hashlib.sha256(f"{wf.source_revision}:{issue['key']}".encode()).hexdigest()[:16]
            choices = ['Keep', 'Remove'] if issue['column'] is None else ['Keep', 'Exclude']
            value = wf.duplicate_decision if issue['column'] is None else wf.inspect_decisions.get(issue['column'], 'Keep')
            # One durable decision per column even when it has several issues.
            key += '_' + str(i)
            st.session_state[key] = value
            right.selectbox('Your decision', choices, key=key, on_change=change, args=(issue['key'], key))
    proposed = reviewed_frame(wf.analysis_df, wf.inspect_decisions, wf.duplicate_decision)
    st.caption(f'After your choices: {len(proposed):,} rows and {len(proposed.columns):,} columns. The uploaded table is preserved.')
    if st.button('Confirm review and explore', type='primary', icon=':material/arrow_forward:', disabled=proposed.empty):
        wf.complete('inspect'); st.switch_page(st.session_state.pages['explore'])
render()
