import hashlib
import streamlit as st
from src import ui
from src.agent_ui import column_guide
from src.eda import audit, reviewed_frame

wf = st.session_state.wf

def change(key, widget):
    value=st.session_state[widget]
    old=wf.duplicate_decision if key=='duplicates' else wf.inspect_decisions.get(key,'Keep')
    if old!=value: ui.apply_change('inspect',lambda:wf.decide_inspect(key,value))

def render():
    if not wf.is_unlocked('inspect'):
        ui.placeholder('inspect'); return
    ui.header('Can I trust this data?', 'Check what FinSight found, then confirm.', 2)
    wf.seed_inspect_defaults()
    issues = audit(wf.analysis_df, wf.column_types)
    with st.container(border=True, key='result_card'):
        frame = wf.analysis_df
        if issues: st.markdown(f"### :material/rule: {len(issues)} {'thing' if len(issues) == 1 else 'things'} to check")
        else: st.markdown('### :green[:material/check_circle:] Your data looks good')
        st.write('FinSight looked for missing values, repeated rows, reference codes and unusual columns.' + (' Please decide on the points below.' if issues else ' It found no problems.'))
        ui.metrics([('Rows', f'{len(frame):,}'), ('Columns', f'{len(frame.columns):,}'), ('Empty cells', f'{frame.isna().mean().mean():.1%}' if frame.size else '0.0%'), ('Repeated rows', f'{int(frame.duplicated().sum()):,}')])
    column_guide(wf, ask_here=True)
    for i, issue in enumerate(issues):
        with st.container(border=True, key=f'check_card_{i}'):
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
    if issues: st.caption(f'After your choices: {len(proposed):,} rows and {len(proposed.columns):,} columns. Your original file stays unchanged.')
    if ui.next_button('inspect', 'Confirm and continue', disabled=proposed.empty, hint='Keep at least one row.'):
        wf.complete('inspect'); st.switch_page(st.session_state.pages['explore'])
render()
