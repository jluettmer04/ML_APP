import streamlit as st
from src import ui
from src.agent_ui import request, current, render_answer
from src.problem import TASKS, validate_problem
from src.tools import levels, roles

wf=st.session_state.wf

def goal_change():
    value=st.session_state.problem_goal_widget
    if value!=wf.problem_goal: ui.apply_change('define',lambda:wf.set_goal(value))

def edit(field,key):
    value=st.session_state[key]
    changes={'task':value,'target':None,'event':None,'leakage':[]} if field=='task' else ({'target':value,'event':None,'leakage':[]} if field=='target' else {field:value})
    if any(wf.problem_draft.get(k)!=v for k,v in changes.items()):ui.apply_change('define',lambda:wf.update_problem_draft(**changes))

def select(label,field,options):
    key='problem_manual_'+field
    value=wf.problem_draft.get(field,options[0]);value=value if value in options else options[0]
    st.session_state[key]=value
    return st.selectbox(label,options,key=key,format_func=lambda v:'Choose a column' if v is None else str(v),on_change=edit,args=(field,key))

def render():
    if not wf.is_unlocked('define'):
        ui.placeholder('define');return
    ui.header('What decision should this analysis support?', 'Describe your goal, review the proposal, and confirm the problem in your own terms.',4)
    if 'problem_goal_widget' not in st.session_state: st.session_state.problem_goal_widget=wf.problem_goal
    st.text_area('Your business goal',key='problem_goal_widget',on_change=goal_change,placeholder='What would you like to predict, estimate, or group?',height=80,max_chars=1000)
    if st.button('Propose a problem',icon=':material/auto_awesome:',disabled=not bool(wf.problem_goal.strip())):
        request(wf,'define',wf.problem_goal);st.rerun()
    answer=current(wf,'define')
    if answer:
        with st.expander('Agent explanation and evidence'): render_answer(answer)
    st.subheader('Confirm or change the plan')
    st.caption('The agent proposes; you choose. Potential leakage means information that may not be available when a decision is made.')
    task=select('Problem type','task',TASKS)
    target=None;event=None
    if task!='Clustering':
        target=select('Target column','target',[None]+[c for c in wf.analysis_df if roles(wf).get(c) not in ('Identifier','Ignore')])
        if target is not None:
            mapping=levels(wf,target)
            if task=='Classification' and len(mapping)==2:
                key='problem_manual_event';value=wf.problem_draft.get('event');st.session_state[key]=value if value in mapping else None
                event=st.selectbox('Which event do you want to catch?',[None]+list(mapping),format_func=lambda t:'Choose the event' if t is None else str(mapping[t]),key=key,on_change=edit,args=('event',key))
                st.caption('Actual event labels are shown here only; the agent receives anonymous group tokens.')
    available=[c for c in wf.analysis_df if c!=target]
    key='problem_manual_leakage';st.session_state[key]=[c for c in wf.problem_draft.get('leakage',[]) if c in available]
    leakage=st.multiselect('Possible leakage: exclude these inputs later',available,key=key,on_change=edit,args=('leakage',key))
    proposal={'task':task,'target':target,'event':event,'leakage':leakage}
    errors=validate_problem(wf,proposal)
    if not wf.problem_goal.strip(): errors.insert(0,'Describe the business goal before confirming the plan.')
    for error in errors: st.warning(error)
    if wf.problem: st.success('Problem confirmed. Prepare is unlocked.')
    if st.button('Confirm problem and continue',type='primary',icon=':material/arrow_forward:',disabled=bool(errors)):
        if wf.problem and any(wf.problem.get(k)!=v for k,v in proposal.items()):
            if not ui.apply_change('define',lambda:wf.confirm_problem(proposal)):return
        else: wf.confirm_problem(proposal)
        st.switch_page(st.session_state.pages['prepare'])
render()
