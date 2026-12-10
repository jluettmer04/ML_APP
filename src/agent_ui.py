"""Explicit-action agent UI; rendering never initiates network calls."""
import streamlit as st
from src.agent import ask, context_key
from src.tools import run_sql
from src.eda import style, COLORS

GUIDANCE={
 'home':('Start with a dataset','Choose your own file or a generated example. Review its contents before making an analysis decision.'),
 'upload':('Confirm how the spreadsheet is read','Check the preview and correct any types or file settings. Confirm only when the table matches your source.'),
 'inspect':('Review the evidence before changing the table','Each flagged issue has a recommended action. Keep or exclude a column only after deciding whether it is useful.'),
 'explore':('Look for patterns before defining the prediction task','Compare distributions and associations in the reviewed data. Choose an outcome explicitly when comparing groups.'),
 'prepare':('Choose inputs that are available at decision time','Review the reason for every included or excluded column. Sensitive attributes start off, and automatic leakage checks run only after the training split is reserved.'),
 'define':('Describe the financial decision you want to support','The agent can propose a task and target from summary evidence. You decide which event matters and which inputs are available at decision time.'),
}


def request(wf, step, question):
    with st.status('FinSight is checking the evidence…', expanded=True) as status:
        try: answer=ask(wf,step,question,progress=lambda message:st.write(message))
        except Exception: answer={'notice':'The question could not be processed safely. Remove record-level values and use the manual controls.'}
        status.update(label='Check complete',state='complete',expanded=False)
    wf.agent_latest[step]={'context':context_key(wf,step),'answer':answer}
    wf.agent_rejected.discard(context_key(wf,step))
    wf.agent_accepted.discard(context_key(wf,step))
    return answer


def current(wf,step):
    value=wf.agent_latest.get(step,{})
    return value.get('answer') if value.get('context')==context_key(wf,step) else None


def apply_proposal(wf, step, answer):
    from src.problem import validate_problem
    from src.tools import read_tool
    plan=answer['plan']
    if answer.get('validation_errors'): raise ValueError('Correct the proposal with the manual controls.')
    if plan['action']=='problem':
        if step!='define' or not wf.is_unlocked('define'): raise ValueError('Confirm the earlier steps before defining a problem.')
        draft={'task':plan['task'],'target':plan['target'],'event':plan['event'],'leakage':[x['column'] for x in plan['leakage']]}
        if validate_problem(wf,draft): raise ValueError('The proposal is no longer valid.')
        wf.update_problem_draft(**draft)
        for key in list(st.session_state):
            if key.startswith('problem_manual_'): st.session_state.pop(key,None)
    elif plan['action']=='prepare':
        if step!='prepare' or not wf.is_unlocked('prepare'):raise ValueError('Confirm the problem and open Prepare first.')
        columns=set(wf.analysis_df)-{wf.problem.get('target')}
        if {v['column'] for v in plan['features']}!=columns:raise ValueError('Recheck the available inputs first.')
        wf.prepare_draft['choices']={v['column']:v['use'] for v in plan['features']}
        wf.prepare_draft['reasons']={v['column']:v['reason'] for v in plan['features']}
        st.session_state.pop('prepare_editor',None)
    elif plan['action']=='inspect':
        if step!='inspect' or not wf.is_unlocked('inspect'): raise ValueError('Open Inspect to accept inspection changes.')
        issues=read_tool(wf,'quality_findings',{})['findings']
        valid={issue['column'] for issue in issues if issue['column']}
        if not set(plan['inspect_columns'])<=valid: raise ValueError('Recheck these columns first.')
        if plan['remove_duplicates'] and not any(i['column'] is None for i in issues):
            raise ValueError('There is no duplicate-row finding.')
        for col in plan['inspect_columns']: wf.decide_inspect(col,'Exclude')
        if plan['remove_duplicates']:
            wf.decide_inspect('duplicates','Remove')
    # Guide acceptance is an acknowledgement, never step completion.
    wf.agent_accepted.add(context_key(wf,step))


def proposal_card(step):
    if step not in GUIDANCE: return
    wf=st.session_state.wf; answer=current(wf,step); key=context_key(wf,step)
    if key in wf.agent_rejected: answer=None
    plan=(answer or {}).get('plan')
    suggestion,reason=GUIDANCE[step]
    with st.container(border=True,key='agent_proposal'):
        st.caption('FINSIGHT AGENT · PROPOSAL' if plan else 'FINSIGHT AGENT · NEXT ACTION')
        st.markdown('**'+(plan['suggestion'] if plan else suggestion).replace('*','')+'**')
        st.text(' '.join(plan['reason']) if plan else reason)
        if step in ('define','prepare') and wf.typed_df is not None:
            from src.dataio import category_question
            from src.tools import roles
            frame=wf.analysis_df
            for col in frame:
                question=category_question(frame[col]) if roles(wf).get(col)=='Number' else None
                if question:st.info(col+': '+question)
        if answer and answer.get('notice'): st.info(answer['notice'])
        if plan:
            if plan['action']=='problem':
                from src.tools import levels
                event=levels(wf,plan['target']).get(plan['event']) if plan['target'] else None
                st.caption(f"Proposed task: {plan['task']} · Target: {plan['target'] or 'No target'}")
                st.caption(f"Event to catch: {event if event is not None else 'Not applicable'} · Possible leakage: {', '.join(v['column'] for v in plan['leakage']) or 'None proposed'}")
            if plan['action']=='inspect': st.caption('Proposed exclusions: '+(', '.join(plan['inspect_columns']) or 'None')+(' · Remove repeated rows' if plan['remove_duplicates'] else ''))
            for error in answer.get('validation_errors',[]): st.warning(error)
            st.caption('Tools used: '+', '.join(t['tool'] for t in answer['trace']))
        cols=st.columns([1,1,1,1,2])
        if cols[0].button('Accept',key='agent_accept_'+step,disabled=bool(answer and answer.get('validation_errors'))):
            if plan:
                try:
                    from src import ui
                    if plan['action'] in ('problem','inspect'):
                        ui.apply_change('define' if plan['action']=='problem' else 'inspect',lambda:apply_proposal(wf,step,answer))
                    elif plan['action']=='prepare' and wf.is_complete('prepare'):
                        ui.apply_change('prepare',lambda:(wf.reopen_preparation(),apply_proposal(wf,step,answer)),'Accepting changed inputs resets later modeling work. The reserved training and test rows stay the same.')
                    else:apply_proposal(wf,step,answer)
                    st.rerun()
                except ValueError as exc: st.warning(str(exc))
            else: st.info('Use the controls below to carry out this next action. No data has been changed.')
        if cols[1].button('Change',key='agent_change_'+step):
            st.info('Use the manual controls below, or describe your preferred change in Ask FinSight.')
        if cols[2].button('Ask why',key='agent_why_'+step):
            request(wf,step,'Explain why this proposed action fits the goal: '+(plan['suggestion'] if plan else suggestion)+'. Business goal: '+wf.problem_goal);st.rerun()
        if cols[3].button('Reject',key='agent_reject_'+step):
            wf.agent_rejected.add(key); st.info('Proposal rejected. Manual controls remain available.')
        if cols[4].button('Ask agent to plan',key='agent_plan_'+step):
            request(wf,step,'Propose the next action for this workflow step using summary evidence. '+wf.problem_goal);st.rerun()
        if key in wf.agent_accepted: st.caption('Accepted. Review the controls below before completing this step.')


def render_answer(answer):
    if answer.get('notice'):
        st.info(answer['notice']);return
    plan=answer['plan'];st.text(plan['answer'])
    st.caption('Tools used: '+', '.join(t['tool'] for t in answer['trace']))
    with st.expander('Calculated evidence'):
        for fact in answer['facts']:
            st.caption(f"{fact['tool']} / {fact['path']}")
            if isinstance(fact['value'],(list,dict)): st.json(fact['value'])
            else: st.text(format(fact['value'],',') if type(fact['value']) in (int,float) else str(fact['value']))
    if plan['leakage']:
        for item in plan['leakage']: st.text(f"Possible leakage: {item['column']}. {item['reason']}")
    if plan['sql']:
        with st.expander('View code'): st.code(plan['sql']['query'],language='sql')
    if answer.get('sql_notice'): st.warning(answer['sql_notice'])
    if 'sql_result' in answer:
        result=answer['sql_result'];st.caption('Calculated locally. These query results were not sent to OpenAI.'+(' Showing the first 1,000 result rows.' if answer['sql_truncated'] else ''))
        sql=plan['sql'];x,y=sql['x'],sql['y']
        import plotly.express as px
        if sql['chart']!='table' and x in result and (sql['chart']=='histogram' or y in result):
            try:
                chart=getattr(px,sql['chart'])(result,x=x,**({'y':y} if sql['chart']!='histogram' else {}),color_discrete_sequence=COLORS)
                st.plotly_chart(style(chart),width='stretch',key='agent_sql_chart')
            except Exception: st.dataframe(result,hide_index=True,key='agent_sql_table')
        else: st.dataframe(result,hide_index=True,key='agent_sql_table')
    with st.expander('Evidence used'):
        for entry in answer['trace']: st.json(entry)


def chat(step):
    wf=st.session_state.wf
    with st.expander('Ask FinSight',icon=':material/chat:'):
        st.caption('Only schema and summary statistics reach OpenAI. Do not enter customer records. SQL results stay local.')
        with st.form('agent_chat_form',clear_on_submit=True):
            question=st.text_input('Your question',key='agent_question',placeholder='Compare averages across groups',max_chars=1000)
            submit=st.form_submit_button('Ask agent')
        if submit and question.strip():
            answer=request(wf,step,question)
            wf.chat_history.append({'step':step,'context':context_key(wf,step),'answer':answer})
            st.rerun()
        relevant=[entry for entry in wf.chat_history if entry.get('context')==context_key(wf,step)]
        if relevant: st.caption('Your agent answer is shown in the workspace.')
        st.caption('AI requests used this session: '+str(wf.agent_calls))
        with st.expander('Local SQL · no AI needed'):
            st.caption('Read the in-memory table named dataset. This never calls OpenAI.')
            with st.form('manual_sql_form'):
                query=st.text_area('SQL query',max_chars=12000,key='manual_sql_query')
                run=st.form_submit_button('Run local query',disabled=wf.typed_df is None)
            if run:
                try:
                    result,truncated=run_sql(wf.analysis_df,query)
                    wf.agent_manual_sql={'context':context_key(wf,step),'query':query,'result':result,'truncated':truncated}
                except Exception: st.warning('Query blocked or unable to finish. Use a single permitted SELECT over dataset.')


def workspace_answer(step):
    wf=st.session_state.wf
    relevant=[entry for entry in wf.chat_history if entry.get('context')==context_key(wf,step)]
    if relevant and step!='define':
        st.subheader('Agent answer')
        render_answer(relevant[-1]['answer'])
    local=wf.agent_manual_sql
    if local.get('context')==context_key(wf,step):
        st.subheader('Local query result')
        st.caption('These results stay on this app server. '+('Showing the first 1,000 rows.' if local['truncated'] else ''))
        st.dataframe(local['result'],hide_index=True,key='manual_sql_result')
        with st.expander('View code'): st.code(local['query'],language='sql')
