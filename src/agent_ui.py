"""The agent panel: one chat, one proposal card. Rendering never starts a network call."""
import streamlit as st
from src.agent import ask, context_key, data_key
from src.eda import style, COLORS, numeric_columns
from src.preprocessing import is_year
from src.tools import levels, label_text, label_counts, roles

PLAN_REQUEST = {
    'inspect': 'Which columns or repeated rows should be left out, and why?',
    'explore': 'What stands out most in this data for the business goal?',
    'define': 'Propose the problem to solve.',
    'prepare': 'Which inputs should the model use, and which should be left out?',
}
PLAN_LABEL = {'inspect': 'Ask the agent to review the data', 'explore': 'Ask the agent what stands out', 'prepare': 'Ask the agent which inputs to use'}
PLAIN_TOOLS = {
    'dataset_profile': 'Read the summary of every column',
    'column_profile': 'Looked at one column in detail',
    'quality_findings': 'Checked for missing values, repeated rows and reference codes',
    'correlations': 'Checked which numbers move together',
    'compare_by_outcome': 'Compared groups in the data',
    'preparation_plan': 'Reviewed the role of each input column',
    'model_results': 'Read the model results',
    'run_query': 'Calculated the answer from your data',
}
TASK_WORDS = {'Classification': 'Predict a category', 'Regression': 'Predict a number', 'Clustering': 'Find similar groups'}
SILENT_STEPS = ('home', 'upload')


# --- what the columns mean ---------------------------------------------------------------------
def column_guide(wf, ask_here=False):
    """The AI's guess at every column, with a caution note. A click starts it; other pages only show it again."""
    import pandas as pd
    from src.columns_guide import describe, stored
    guide = stored(wf)
    def show():
        st.write(text(guide['summary']))
        st.warning('**Please double-check.** The AI guessed this from column names and summary numbers, so it can be wrong. Confirm it with whoever made the file before you rely on it.', icon=':material/warning:')
        st.dataframe(pd.DataFrame(guide['rows']), hide_index=True, width='stretch', height=min(560, 36 * (len(guide['rows']) + 1) + 4), column_config={'Column': st.column_config.TextColumn(width=130), 'Probably means': st.column_config.TextColumn(width='large'), 'How sure': st.column_config.TextColumn(width=85)})
        if guide['left_out']: st.caption(f"The last {guide['left_out']:,} columns are not listed.")
    if not ask_here:
        if guide:
            with st.expander('What do the columns mean?', icon=':material/auto_awesome:'): show()
        return
    with st.container(border=True, key='use_case_columns'):
        left, right = st.columns([3, 1.4], vertical_alignment='center')
        left.markdown('**What do the columns mean?**')
        if guide: show(); return
        left.caption('Optional. The AI explains every column in plain words.')
        if right.button('Explain my columns', key='explain_columns', icon=':material/auto_awesome:', width='stretch'):
            with st.spinner('FinSight is reading the column names…'): result = describe(wf)
            if 'notice' in result: st.info(result['notice'])
            else: st.rerun()


# --- asking -----------------------------------------------------------------------------------
def request(wf, step, question, shown=None, chat=True):
    """Ask the agent after an explicit user action; keep the conversation and any real proposal."""
    with st.status('FinSight is thinking…', expanded=False) as status:
        try: answer = ask(wf, step, question, progress=lambda message: status.update(label=message + '…'))
        except ValueError as exc: answer = {'notice': str(exc)}
        except Exception: answer = {'notice': 'That question could not be processed. Please try it in other words.'}
        status.update(label='Done', state='complete', expanded=False)
    plan = answer.get('plan')
    if plan and plan['action'] != 'guide':
        wf.agent_latest[step] = {'context': context_key(wf, step), 'answer': answer}
        wf.agent_accepted.discard(context_key(wf, step))
    elif step == 'define' and not chat:
        wf.agent_latest[step] = {'context': context_key(wf, step), 'answer': answer}
    if chat: wf.chat_history.append({'step': step, 'data': data_key(wf), 'question': shown or question, 'answer': answer})
    return answer


def current(wf, step):
    value = wf.agent_latest.get(step, {})
    return value.get('answer') if value.get('context') == context_key(wf, step) else None


def apply_proposal(wf, step, answer):
    """Write an accepted proposal into the draft of this step. It never completes the step."""
    from src.problem import validate_problem
    from src.tools import read_tool
    plan = answer['plan']
    if answer.get('validation_errors'): raise ValueError('This proposal needs a change first. Use the fields under Change.')
    if plan['action'] == 'problem':
        if step != 'define' or not wf.is_unlocked('define'): raise ValueError('Confirm the earlier steps before defining a problem.')
        draft = {'task': plan['task'], 'target': plan['target'], 'event': plan['event'], 'leakage': [x['column'] for x in plan['leakage']]}
        if validate_problem(wf, draft): raise ValueError('The proposal is no longer valid.')
        wf.update_problem_draft(**draft)
        if not wf.problem_goal.strip():
            # The plan came from a question in the help panel, so it is also the goal.
            wf.problem_goal = plan['suggestion'].strip()[:1000]
            st.session_state.pop('problem_goal_widget', None)
            wf.agent_latest[step] = {'context': context_key(wf, step), 'answer': answer}
        for key in list(st.session_state):
            if key.startswith('problem_manual_'): st.session_state.pop(key, None)
    elif plan['action'] == 'inspect':
        if step != 'inspect' or not wf.is_unlocked('inspect'): raise ValueError('Open Inspect to accept these changes.')
        issues = read_tool(wf, 'quality_findings', {})['findings']
        if not set(plan['inspect_columns']) <= {i['column'] for i in issues if i['column']}: raise ValueError('Recheck these columns first.')
        if plan['remove_duplicates'] and not any(i['column'] is None for i in issues): raise ValueError('There are no repeated rows.')
        for col in plan['inspect_columns']: wf.decide_inspect(col, 'Exclude')
        if plan['remove_duplicates']: wf.decide_inspect('duplicates', 'Remove')
    elif plan['action'] == 'prepare':
        if step != 'prepare' or not wf.is_unlocked('prepare'): raise ValueError('Confirm the problem and open Prepare first.')
        if {v['column'] for v in plan['features']} != set(wf.analysis_df) - {(wf.problem or {}).get('target')}: raise ValueError('Recheck the available inputs first.')
        wf.prepare_draft['choices'] = {v['column']: v['use'] for v in plan['features']}
        wf.prepare_draft['reasons'] = {v['column']: v['reason'] for v in plan['features']}
        st.session_state.pop('prepare_editor', None)
    wf.agent_accepted.add(context_key(wf, step))


def accept(wf, step, answer):
    from src import ui
    action = answer['plan']['action']
    if action in ('problem', 'inspect'):
        return ui.apply_change('define' if action == 'problem' else 'inspect', lambda: apply_proposal(wf, step, answer))
    if action == 'prepare' and wf.is_complete('prepare'):
        return ui.apply_change('prepare', lambda: (wf.reopen_preparation(), apply_proposal(wf, step, answer)), 'Accepting changed inputs resets later modeling work. The reserved training and test rows stay the same.')
    apply_proposal(wf, step, answer)
    return True


# --- showing ----------------------------------------------------------------------------------
def text(value):
    """Model text is shown as plain text so it can never become markup or a formula."""
    return value.replace('\\', '\\\\').replace('$', '\\$').replace('*', '\\*').replace('_', '\\_').replace('[', '\\[').replace('`', '\\`').replace('#', '\\#').replace('~', '\\~').replace('<', '&lt;').replace(':', '\\:')


def how_i_got_this(answer):
    with st.expander('How I got this'):
        for name in dict.fromkeys(t['tool'] for t in answer.get('trace', [])):
            st.markdown('- ' + PLAIN_TOOLS.get(name, 'Checked the data'))
        st.caption('Python calculated these figures. The agent saw column summaries only, never individual records.')
        if answer.get('sql'):
            st.caption('View code')
            st.code(answer['sql']['query'], language='sql')


def result_view(answer, key):
    result = answer.get('sql_result')
    if result is None: return
    sql = answer['sql']; x, y = sql.get('x'), sql.get('y')
    result = result.copy()
    for c in result:
        if result[c].map(lambda v: type(v).__name__ == 'Decimal').any(): result[c] = result[c].astype(float)
    if result.shape == (1, 1): st.metric(result.columns[0], _pretty(result.iloc[0, 0], result.columns[0])); return
    if sql.get('chart') != 'table' and x in result and len(result) > 1 and (sql['chart'] == 'histogram' or y in result):
        try:
            import plotly.express as px
            data = result.assign(**{x: result[x].astype(str)}) if sql['chart'] == 'bar' else result
            fig = getattr(px, sql['chart'])(data, x=x, **({'y': y} if sql['chart'] != 'histogram' else {}), color_discrete_sequence=COLORS)
            if sql['chart'] == 'bar':
                fig.update_xaxes(type='category')
                if _is_rate(y, result[y]): fig.update_yaxes(tickformat='.0%', rangemode='tozero')
            fig.for_each_yaxis(lambda a: a.update(title=_label(a.title.text))); fig.for_each_xaxis(lambda a: a.update(title=_label(a.title.text)))
            fig = style(fig); fig.update_layout(height=280, margin=dict(l=20, r=20, t=15, b=40))
            st.plotly_chart(fig, width='stretch', key=f'agent_chart_{key}', config={'displayModeBar': False})
        except Exception: pass
        else:
            with st.expander('View the numbers'): st.dataframe(result, hide_index=True, key=f'agent_table_{key}')
            return
    config = {c: st.column_config.NumberColumn(format='percent') for c in result if _is_rate(c, result[c])}
    st.dataframe(result, hide_index=True, key=f'agent_table_{key}', column_config=config, height=min(320, 36 * (len(result) + 1) + 4))
    if answer.get('sql_truncated'): st.caption('Showing the first 1,000 rows.')


def _label(name):
    return name if not name or '_' not in name else name.replace('_', ' ').capitalize()


def _is_rate(name, values):
    import pandas as pd
    if not any(w in str(name).lower() for w in ('rate', 'share', 'percent', 'pct', 'proportion')): return False
    return pd.api.types.is_numeric_dtype(values) and bool(values.dropna().between(0, 1).all())


def _pretty(value, name):
    if isinstance(value, float): return f'{value:.1%}' if any(w in str(name).lower() for w in ('rate', 'share')) and 0 <= value <= 1 else f'{value:,.2f}'
    return f'{value:,}' if isinstance(value, int) else str(value)


def render_answer(answer, key='answer'):
    if answer.get('notice'): st.info(answer['notice']); return
    plan = answer['plan']
    st.markdown(text(plan['answer']))
    for item in plan['leakage']: st.markdown(f"- **{text(item['column'])}**: {text(item['reason'])}")
    result_view(answer, key)
    how_i_got_this(answer)


def ideas_for(wf, step):
    """Example questions for this step, built from the columns that are actually present."""
    if wf.trained_results:
        first = {'cutoff': ['What does the cutoff mean?', 'What does a missed case cost me?'],
                 'predict': ['How reliable are these predictions?'], 'report': ['How reliable are these predictions?']}.get(step, ['Which model should I choose, and why?'])
        return first + ['Which factors matter most?', 'Explain the results in plain words.', 'What are the limits of this model?', 'What should I do next?']
    frame = wf.analysis_df; kinds = roles(wf); target = (wf.problem or {}).get('target')
    usable = [c for c in frame if kinds.get(c) not in ('Identifier', 'Ignore', 'Text')]
    numbers = [c for c in usable if c in numeric_columns(frame) and frame[c].nunique() > 10 and c != target and not is_year(frame, c)]
    groups = [c for c in usable if kinds.get(c) == 'Category' and 2 <= len(label_counts(wf, c)) <= 8 and c != target]
    ideas = []
    binary = [c for c in usable if kinds.get(c) == 'Category' and frame[c].nunique() == 2]
    outcome = target if target in usable else None
    many = [c for c in groups if frame[c].nunique() > 2] or groups
    years = [c for c in usable if is_year(frame, c)]
    if outcome and many: ideas.append(f'How does {outcome} differ by {many[0]}?')
    elif outcome in numbers + numeric_columns(frame) and years: ideas.append(f'How did {outcome} change over the years?')
    elif numbers and many: ideas.append(f'What is the average {numbers[0]} per {many[0]}?')
    elif numbers and years: ideas.append(f'How did {numbers[0]} change over the years?')
    ideas.append('Which columns should I leave out, and why?' if step in ('inspect', 'prepare') or target else 'What could I predict with this data?')
    if len(numbers) > 1: ideas.append('Which numbers move together most?')
    elif binary: ideas.append(f'How common is each value of {binary[-1]}?')
    ideas += ['What should I be careful about in this data?', 'What could I predict with this data?', 'Explain this data in plain words.', 'What should I do next?']
    return [i for i in dict.fromkeys(ideas) if len(i) <= 80]


def suggestions(wf, step):
    """Three questions that were not asked yet, so there is always something to click."""
    asked = {e['question'] for e in wf.chat_history if e.get('data') == data_key(wf)}
    ideas = ideas_for(wf, step); fresh = [i for i in ideas if i not in asked]
    return (fresh + [i for i in ideas if i in asked])[:3]


def proposal(wf, step):
    """The card appears only for a real proposal the user can accept."""
    answer = current(wf, step)
    if not answer: return False
    if answer.get('notice'): st.info(answer['notice']); return False
    plan = answer['plan']; accepted = context_key(wf, step) in wf.agent_accepted
    if plan['action'] == 'guide':
        with st.container(border=True, key='agent_proposal'): render_answer(answer, f'guide_{step}')
        return False
    with st.container(border=True, key='agent_proposal'):
        st.caption(':material/auto_awesome: FINSIGHT SUGGESTS')
        st.markdown('**' + text(plan['suggestion']) + '**')
        st.markdown(text(' '.join(plan['reason'])))
        if plan['action'] == 'problem':
            event = levels(wf, plan['target']).get(plan['event']) if plan['target'] else None
            details = [f"**What to do:** {TASK_WORDS.get(plan['task'], 'Choose a task')}"]
            if plan['target']: details.append(f"**Column:** {text(plan['target'])}")
            if event is not None: details.append(f'**Outcome to catch:** {text(label_text(event))}')
            st.markdown('   '.join(details))
            if plan['leakage']: st.caption('Check these first, they may not be known in time: ' + ', '.join(text(v['column']) for v in plan['leakage']))
        elif plan['action'] == 'inspect':
            st.markdown('**Leave out:** ' + (', '.join(map(text, plan['inspect_columns'])) or 'no columns') + ('   **Remove repeated rows**' if plan['remove_duplicates'] else ''))
        elif plan['action'] == 'prepare':
            out = [v['column'] for v in plan['features'] if not v['use']]
            st.markdown(f"**Use:** {len(plan['features']) - len(out)} columns   **Leave out:** {len(out)} columns")
            if out: st.caption('Left out: ' + ', '.join(text(c) for c in out[:12]) + (f' and {len(out) - 12} more' if len(out) > 12 else ''))
        if answer.get('caution'): st.caption(':material/schedule: ' + text(answer['caution']))
        for error in answer.get('validation_errors', []): st.warning(error)
        if accepted and step != 'define': st.success('Accepted. Check the result below and confirm this step.', icon=':material/check:')
        with st.container(horizontal=True):
            if not accepted and st.button('Accept', key='agent_accept_' + step, type='primary', disabled=bool(answer.get('validation_errors'))):
                try: accept(wf, step, answer); st.rerun()
                except ValueError as exc: st.warning(str(exc))
            if step != 'define' and st.button('Change', key='agent_change_' + step):
                st.session_state['agent_manual_' + step] = True; st.rerun()
            if st.button('Ask why', key='agent_why_' + step):
                request(wf, step, 'Explain in plain words why you suggested this, and what could speak against it: ' + plan['suggestion'], shown='Why do you suggest this?'); st.rerun()
        if st.session_state.get('agent_manual_' + step) and step != 'define':
            st.info('You can change every choice in the fields below.')
        how_i_got_this(answer)
    return True


def conversation(wf, step):
    key = data_key(wf)
    entries = [e for e in wf.chat_history if e.get('data') == key]
    here = entries[-1:] if entries and entries[-1]['step'] == step else []
    for i, entry in enumerate(here):
        with st.chat_message('user', avatar=':material/person:'): st.markdown(text(entry['question']))
        with st.chat_message('assistant', avatar=':material/account_balance:'): render_answer(entry['answer'], f'now_{len(entries)}_{i}')
    earlier = entries[:len(entries) - len(here)]
    if earlier:
        with st.expander(f'Earlier questions ({len(earlier)})'):
            for i, entry in reversed(list(enumerate(earlier))):
                with st.chat_message('user', avatar=':material/person:'): st.markdown(text(entry['question']))
                with st.chat_message('assistant', avatar=':material/account_balance:'):
                    if entry['answer'].get('notice'): st.info(entry['answer']['notice'])
                    else: st.markdown(text(entry['answer']['plan']['answer']))
    return bool(here)


def agent_open(step):
    wf = st.session_state.wf
    return bool(step) and step not in SILENT_STEPS and wf.typed_df is not None and wf.is_unlocked(step)


def panel(step):
    """The chat beside every page. Proposals appear on the page itself, next to what they change."""
    wf = st.session_state.wf
    if not agent_open(step): return
    answer = current(wf, step)
    has_card = step == 'define' or bool(answer and answer.get('plan') and answer['plan']['action'] != 'guide')
    with st.container(border=True, key='agent_panel'):
        st.markdown(':material/help: **Need help?**')
        st.caption('Optional. Ask FinSight about your data, or pick a question.')
        conversation(wf, step)
        working = st.container()
        question = st.chat_input('Ask anything about your data', key='agent_question_' + step, max_chars=1000)
        with st.container(key='agent_ideas'):
            if step in PLAN_LABEL and not has_card and st.button(PLAN_LABEL[step], key='agent_plan_' + step, icon=':material/auto_awesome:', width='stretch'):
                with working: request(wf, step, PLAN_REQUEST[step], shown=PLAN_LABEL[step].replace('Ask the agent', 'Please tell me').replace('Please tell me to', 'Please'))
                st.rerun()
            for i, idea in enumerate(suggestions(wf, step)):
                if st.button(idea, key=f'agent_idea_{step}_{i}', type='tertiary', width='stretch'): question = idea
        if question and question.strip():
            with working:
                with st.chat_message('user', avatar=':material/person:'): st.markdown(text(question))
                request(wf, step, question)
            st.rerun()


def proposal_card(step):
    """Called by the shared page header. Define problem places its proposal itself, after the goal."""
    if step != 'define' and agent_open(step): proposal(st.session_state.wf, step)
