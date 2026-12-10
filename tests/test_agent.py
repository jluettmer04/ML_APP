import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from src.state import WorkflowState
from src.dataio import schema_for
from src.agent import ask, validate_output, context_key, unverified_numbers, known_numbers, SESSION_CALL_LIMIT
from src.tools import read_tool, run_sql, validate_sql, query_for_agent, tool_schemas
from src.problem import validate_problem

APP = str(Path(__file__).resolve().parents[1] / 'app.py')


def state():
    f = pd.DataFrame({'opaque-ref': [f'PRIVATE-{i}' for i in range(30)], 'cash_17': np.arange(30) * 1.25, 'zone odd': ['ZONE_A', 'ZONE_B'] * 15, 'finish?': ['yes'] * 8 + ['no'] * 22})
    wf = WorkflowState(); wf.set_source('not_sent.csv', b'fixture'); wf.confirm_upload(f, schema_for(f), 'fixture', 'Auto'); return wf


def plan():
    return dict(suggestion='Predict who will finish', reason=['The column has two clear outcomes.', 'You decide which outcome matters.'], answer='You can predict finish? from the other columns.', action='problem', task='Classification', target='finish?', event='yes', leakage=[], inspect_columns=[], remove_duplicates=False, features=[])


def guide(answer):
    return {**plan(), 'answer': answer, 'action': 'guide', 'task': None, 'target': None, 'event': None}


class Mock:
    """Replays tool calls; the last proposal repeats."""
    def __init__(self, proposal=None, first=()):
        self.inputs = []; self.proposal = proposal or plan(); self.first = list(first); self.responses = SimpleNamespace(create=self.create)
    def create(self, **kwargs):
        self.inputs.append(copy.deepcopy(kwargs))
        name, args = self.first.pop(0) if self.first else ('present_proposal', self.proposal)
        return SimpleNamespace(output=[SimpleNamespace(type='function_call', name=name, arguments=json.dumps(args), call_id=str(len(self.inputs)))])


def sql(query, chart='table', x=None, y=None): return 'run_query', {'query': query, 'chart': chart, 'x': x, 'y': y}


def test_one_call_answers_and_no_records_leave():
    wf = state(); client = Mock(); result = ask(wf, 'define', 'Predict the outcome', client=client)
    assert not result.get('notice') and not result['validation_errors'] and len(client.inputs) == 1
    sent = str(client.inputs)
    assert 'PRIVATE-' not in sent and 'not_sent.csv' not in sent
    assert 'ZONE_A' in sent and "yes" in sent, 'category labels with counts give the agent meaning'
    assert wf.problem is None and wf.completed == ['upload']
    assert ask(wf, 'define', 'Predict the outcome', client=client) is result and len(client.inputs) == 1


def test_rare_labels_and_text_are_not_sent():
    f = pd.DataFrame({'segment': ['big'] * 30 + ['SECRET_RARE'] * 2, 'note': [f'free text number {i % 25} here' for i in range(32)], 'v': range(32)})
    wf = WorkflowState(); wf.set_source('x.csv', b'y'); schema = schema_for(f); schema.loc[schema.Column == 'note', 'Use as'] = 'Text'
    wf.confirm_upload(f, schema, 's', 'Auto'); sent = json.dumps(read_tool(wf, 'dataset_profile', {}))
    assert 'SECRET_RARE' not in sent and 'rare values' in sent and 'free text' not in sent


def test_questions_with_numbers_are_allowed_but_identifiers_are_not():
    wf = state()
    for question in ['Who defaults within 90 days?', 'Top 10 zones', 'Cutoff 0.3?', 'Compare yes and no in ZONE_A']:
        client = Mock(guide('Here is what I can say.')); ask(wf, 'explore', question, client=client); assert client.inputs
    client = Mock()
    with pytest.raises(ValueError): ask(wf, 'define', 'Inspect PRIVATE-12', client=client)
    assert not client.inputs


def test_numeric_identifiers_do_not_block_ordinary_numbers():
    f = pd.DataFrame({'ref': range(1, 101), 'amount': np.arange(100) * 1.5}); wf = WorkflowState(); wf.set_source('x.csv', b'y'); wf.confirm_upload(f, schema_for(f), 's', 'Auto')
    assert wf.column_types.set_index('Column').loc['ref', 'Use as'] == 'Identifier'
    client = Mock(guide('Fine.')); ask(wf, 'explore', 'Compare customers over 60 and under 60', client=client); assert client.inputs
    with pytest.raises(ValueError): ask(wf, 'explore', 'What about customer 60?', client=Mock())


@pytest.mark.parametrize('sentence,ok', [
    ('The rate is 23.4%.', True), ('The rate is 23%.', True), ('The rate is 0.234.', True), ('The rate is 31%.', False), ('About 77% did not default.', True),
    ('There are 5,000 customers.', True), ('There are 5k customers.', True), ('There are 4,900 customers.', False), ('Income is about $39,400.', True), ('One or two groups differ.', True),
    ('The target in column cash_17 works.', True), ('The change is -0.42.', True), ('Age 60 matters.', True), ('It is 99.', False),
])
def test_every_number_is_checked_by_python(sentence, ok):
    numbers = known_numbers([{'rows': 5000, 'share': .2342, 'mean': 39442.7, 'r': -.4211}], 'Compare customers over 60')
    assert bool(unverified_numbers(sentence, ['cash_17'], numbers)) is not ok


def test_wrong_number_is_retried_once_then_removed():
    wf = state(); client = Mock(guide('There are 999 defaults. The data has 30 rows.'))
    result = ask(wf, 'explore', 'How many?', client=client)
    assert len(client.inputs) == 2 and 'please_correct' in str(client.inputs[1])
    assert '999' not in result['plan']['answer'] and '30 rows' in result['plan']['answer']


def test_session_budget_and_failures(monkeypatch):
    wf = state(); wf.agent_calls = SESSION_CALL_LIMIT; client = Mock()
    assert 'limit' in ask(wf, 'define', 'Another question', client=client)['notice'] and not client.inputs
    wf = state(); monkeypatch.setattr('src.agent.configured_client', lambda: (None, 'unused'))
    assert 'manual' in ask(wf, 'define', 'Predict')['notice']
    class Failure:
        responses = SimpleNamespace(create=lambda **kwargs: (_ for _ in ()).throw(RuntimeError('PRIVATE_API_ERROR')))
    assert 'PRIVATE_API_ERROR' not in str(ask(wf, 'define', 'Predict', client=Failure()))


def test_aggregate_results_are_explained_and_small_groups_stay_local():
    f = pd.DataFrame({'ref': [f'PRIVATE-{i}' for i in range(40)], 'grp': ['a'] * 20 + ['b'] * 18 + ['tiny'] * 2, 'amount': np.arange(40) * 1.0}); wf = WorkflowState(); wf.set_source('x.csv', b'y'); wf.confirm_upload(f, schema_for(f), 's', 'Auto')
    table, _, seen = query_for_agent(wf, 'SELECT grp, AVG(amount) AS mean_amount FROM dataset GROUP BY grp')
    assert len(table) == 3 and 'tiny' not in json.dumps(seen) and len(seen['rows']) == 2 and seen['small_groups_hidden_from_you'] == 1
    for hidden in ['SELECT * FROM dataset', 'SELECT ref, COUNT(*) FROM dataset GROUP BY ref', 'SELECT amount FROM dataset', 'SELECT MAX(ref) FROM dataset', 'SELECT grp, RANK() OVER (ORDER BY amount) FROM dataset', 'WITH t AS (SELECT ref FROM dataset) SELECT MIN(ref) FROM t', "SELECT AVG(amount) FROM dataset WHERE ref='PRIVATE-3'"]:
        _, _, seen = query_for_agent(wf, hidden)
        assert seen.get('rows') is None and 'PRIVATE' not in json.dumps(seen), hidden


def test_query_result_reaches_the_user_and_can_be_quoted():
    wf = state(); client = Mock(guide('The average is 18.1.'), first=[sql('SELECT AVG("cash_17") AS average FROM dataset')])
    result = ask(wf, 'explore', 'Calculate an average', client=client)
    assert result['sql_result'].average.iloc[0] == 18.125 and '18.1' in result['plan']['answer'] and len(client.inputs) == 2


@pytest.mark.parametrize('query', [
    'SELECT 1; SELECT 2', "COPY dataset TO 'x.csv'", 'DELETE FROM dataset', "SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM '/etc/passwd'", 'SELECT * FROM range(1000000000)',
    'SELECT * FROM duckdb_settings()', "SELECT current_setting('access_mode') FROM dataset", "SELECT getenv('HOME') FROM dataset", 'INSTALL httpfs',
    'WITH x AS (DELETE FROM dataset RETURNING *) SELECT * FROM x', 'SELECT * FROM other_table', "SELECT repeat('a',1000000000) FROM dataset", 'SELECT * INTO x FROM dataset', "ATTACH 'x.db'", 'PRAGMA version',
    'WITH RECURSIVE t AS (SELECT 1 AS n UNION ALL SELECT n+1 FROM t) SELECT * FROM t, dataset',
])
def test_sql_rejects_unsafe_statements(query):
    with pytest.raises(Exception): run_sql(pd.DataFrame({'a': [1]}), query)


@pytest.mark.parametrize('query', [
    "SELECT area, AVG(CASE WHEN done='yes' AND cash>1 THEN 1.0 ELSE 0 END) AS rate FROM dataset GROUP BY area ORDER BY rate DESC", 'SELECT area, MEDIAN(cash) FROM dataset GROUP BY 1',
    "SELECT area, SUM(IF(done='yes',1,0)) FROM dataset GROUP BY area", "SELECT COUNT(*) FILTER (WHERE done='yes') FROM dataset", 'SELECT cash, RANK() OVER (ORDER BY cash) FROM dataset',
    "SELECT CASE WHEN cash>=3 OR cash IS NULL THEN 'high' ELSE 'low' END AS grp, COUNT(*) FROM dataset GROUP BY grp", 'SELECT QUANTILE_CONT(cash,0.9), CORR(cash,cash), ROUND(STDDEV(cash),2) FROM dataset',
    'SELECT YEAR(day), MONTH(day), COUNT(*) FROM dataset GROUP BY ALL', "SELECT DATE_TRUNC('month',day) AS m, COUNT(*) FROM dataset GROUP BY m", "SELECT UPPER(area) || '!' FROM dataset WHERE area LIKE 'a%'",
    'WITH t AS (SELECT area, AVG(cash) m FROM dataset GROUP BY area) SELECT * FROM t WHERE m>1',
])
def test_useful_sql_runs(query):
    f = pd.DataFrame({'cash': [1., 3., 6.], 'area': pd.Categorical(['a', 'a', 'b']), 'done': ['yes', 'no', 'yes'], 'day': pd.to_datetime(['2024-01-01', '2024-02-01', '2024-02-03'])})
    assert len(run_sql(f, query)[0])


def test_sql_timeout_and_row_cap():
    f = pd.DataFrame({'a': range(2000)}); result, truncated = run_sql(f, 'SELECT * FROM dataset'); assert len(result) == 1000 and truncated
    with pytest.raises(ValueError, match='time limit'): run_sql(f, 'SELECT count(*) FROM dataset a CROSS JOIN dataset b CROSS JOIN dataset c', timeout=.05)


def test_event_labels_are_translated_and_invented_ones_rejected():
    wf = state(); assert validate_output(wf, plan(), [], 'define')['plan']['event'] == 'class_2'
    with pytest.raises(ValueError): validate_output(wf, {**plan(), 'event': 'maybe'}, [], 'define')
    with pytest.raises(ValueError): validate_output(wf, {**plan(), 'target': 'nope'}, [], 'define')


def test_actions_only_apply_on_their_own_step():
    assert validate_output(state(), plan(), [], 'explore')['plan']['action'] == 'guide'
    assert validate_output(state(), {**plan(), 'action': 'inspect', 'inspect_columns': ['cash_17']}, [], 'inspect')['plan']['action'] == 'guide'
    assert validate_output(state(), {**plan(), 'action': 'inspect', 'inspect_columns': ['opaque-ref', 'cash_17']}, [], 'inspect')['plan']['inspect_columns'] == ['opaque-ref']


def test_problem_validation_and_invalidation():
    wf = state(); p = {'task': 'Classification', 'target': 'finish?', 'event': 'class_2', 'leakage': []}
    assert not validate_problem(wf, p)
    wf.complete('inspect'); wf.complete('explore'); wf.confirm_problem(p); assert wf.is_unlocked('prepare')
    wf.trained_results = {'old': 'model'}; wf.update_problem_draft(target='cash_17')
    assert wf.trained_results == {} and not wf.is_complete('define') and validate_problem(wf, {**p, 'target': 'missing'})
    assert not validate_problem(wf, {'task': 'Clustering', 'target': None, 'event': None, 'leakage': []})


def test_context_changes_and_gate_protect_confirmed_work():
    wf = state(); before = context_key(wf, 'define'); wf.set_goal('Different objective'); assert context_key(wf, 'define') != before
    with pytest.raises(ValueError): wf.confirm_problem({'task': 'Classification', 'target': 'finish?', 'event': 'class_2', 'leakage': []})


def test_accept_is_explicit_and_noop_confirmation_preserves_models():
    from src.agent_ui import apply_proposal
    wf = state(); wf.complete('inspect'); wf.complete('explore'); answer = ask(wf, 'define', 'Propose a task', client=Mock())
    assert wf.problem_draft == {}
    apply_proposal(wf, 'define', answer); assert wf.problem is None and wf.problem_draft['target'] == 'finish?'
    wf.confirm_problem(wf.problem_draft); wf.trained_results = {'old': 'fit'}; wf.confirm_problem(wf.problem_draft)
    assert wf.trained_results == {'old': 'fit'} and wf.problem['event_value'] == 'yes'


def app(wf):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=30).run(); at.session_state.wf = wf; return at


def test_manual_define_flow_and_navigation(monkeypatch):
    monkeypatch.setattr('src.agent.configured_client', lambda: (None, 'offline'))
    wf = state(); wf.complete('inspect'); wf.complete('explore'); at = app(wf)
    at.switch_page('app_pages/04_problem.py').run(); assert not at.exception
    at.text_input(key='problem_goal_widget').set_value('Predict the outcome'); at.button(key='agent_plan_define').click().run()
    assert any('manual' in info.value.lower() for info in at.info)
    at.selectbox(key='problem_manual_target').select('finish?').run(); at.selectbox(key='problem_manual_event').select('class_2').run()
    next(b for b in at.button if b.label == 'Confirm and continue').click().run()
    assert not at.exception and at.session_state.wf.is_complete('define') and at.session_state.wf.problem['event_value'] == 'yes'
    at.switch_page('app_pages/00_home.py').run(); at.switch_page('app_pages/04_problem.py').run(); assert at.session_state.wf.is_complete('define')


def test_proposal_flow_with_agent(monkeypatch):
    client = Mock(); monkeypatch.setattr('src.agent.configured_client', lambda: (client, 'm'))
    wf = state(); wf.complete('inspect'); wf.complete('explore'); at = app(wf); at.switch_page('app_pages/04_problem.py').run()
    at.text_input(key='problem_goal_widget').set_value('Predict who finishes within 90 days'); at.button(key='agent_plan_define').click().run(); assert not at.exception
    assert at.session_state.wf.problem_draft['event'] == 'class_2' and not at.session_state.wf.is_complete('define')  # filled in, never confirmed for the user
    next(b for b in at.button if b.label == 'Confirm and continue').click().run(); assert at.session_state.wf.is_complete('define')


def test_accepting_a_plan_from_the_chat_fills_in_the_goal(monkeypatch):
    client = Mock(); monkeypatch.setattr('src.agent.configured_client', lambda: (client, 'm'))
    wf = state(); wf.complete('inspect'); wf.complete('explore'); at = app(wf); at.switch_page('app_pages/04_problem.py').run()
    at.chat_input(key='agent_question_define').set_value('What could I predict?').run(); assert not at.exception
    assert not at.session_state.wf.problem_goal
    at.button(key='agent_accept_define').click().run(); assert not at.exception
    goal = at.session_state.wf.problem_goal
    assert goal and at.text_input(key='problem_goal_widget').value == goal
    assert not any(b.key == 'agent_accept_define' for b in at.button) and any('FINSIGHT SUGGESTS' in c.value for c in at.caption)
    confirm = next(b for b in at.button if b.label == 'Confirm and continue'); assert not confirm.disabled
    confirm.click().run(); assert at.session_state.wf.is_complete('define')


def test_a_plan_can_be_suggested_without_a_goal(monkeypatch):
    client = Mock(); monkeypatch.setattr('src.agent.configured_client', lambda: (client, 'm'))
    wf = state(); wf.complete('inspect'); wf.complete('explore'); at = app(wf); at.switch_page('app_pages/04_problem.py').run()
    at.button(key='agent_plan_define').click().run(); assert not at.exception
    assert 'no goal yet' in str(client.inputs[0]) and at.text_input(key='problem_goal_widget').value == 'Predict who will finish'
    assert at.session_state.wf.problem_draft['target'] == 'finish?' and not at.session_state.wf.is_complete('define')
    next(b for b in at.button if b.label == 'Confirm and continue').click().run(); assert at.session_state.wf.is_complete('define')


def test_chat_on_the_page(monkeypatch):
    client = Mock(guide('There are 30 rows.'), first=[sql('SELECT "zone odd", COUNT(*) AS n FROM dataset GROUP BY 1', 'bar', 'zone odd', 'n')]); monkeypatch.setattr('src.agent.configured_client', lambda: (client, 'm'))
    wf = state(); wf.complete('inspect'); at = app(wf); at.switch_page('app_pages/03_explore.py').run(); assert not at.exception and not client.inputs
    at.chat_input[0].set_value('How many rows?').run(); assert not at.exception
    assert any('There are 30 rows' in m.value for m in at.markdown)
    at.switch_page('app_pages/02_inspect.py').run(); assert not at.exception and any('Earlier questions' in e.label for e in at.expander)


def test_rendering_never_calls_openai(monkeypatch):
    def forbidden(): raise AssertionError('A rerun tried to reach OpenAI')
    monkeypatch.setattr('src.agent.configured_client', forbidden)
    wf = state(); wf.complete('inspect'); wf.complete('explore'); at = app(wf)
    for page in ['00_home', '01_upload', '02_inspect', '03_explore', '04_problem']: at.switch_page(f'app_pages/{page}.py').run(); assert not at.exception


def test_all_tools_return_summaries_without_records():
    wf = state()
    for name, args in [('dataset_profile', {}), ('column_profile', {'column': 'opaque-ref'}), ('quality_findings', {}), ('correlations', {}), ('compare_by_outcome', {'outcome': 'finish?', 'column': 'cash_17'}), ('compare_by_outcome', {'outcome': 'finish?', 'column': 'zone odd'}), ('workflow_status', {})]:
        assert 'PRIVATE-' not in json.dumps(read_tool(wf, name, args), allow_nan=False)
    assert read_tool(wf, 'compare_by_outcome', {'outcome': 'opaque-ref', 'column': 'cash_17'})['available'] is False
    assert all(t['strict'] for t in tool_schemas())


def test_model_results_are_available_to_the_agent_after_training(monkeypatch):
    import sys, types
    module = types.ModuleType('src.results_summary'); module.results_summary = lambda wf: {'training': {'models': [{'label': 'Random forest', 'mean': .7812}]}}
    monkeypatch.setitem(sys.modules, 'src.results_summary', module)
    wf = state(); client = Mock(guide('Random forest scores 0.78.')); ask(wf, 'explore', 'Which model?', client=client); assert 'Random forest' not in str(client.inputs[0]['input'])
    wf.trained_results = {'forest': {}}; client = Mock(guide('Random forest scores 0.78.')); result = ask(wf, 'explore', 'Which model?', client=client)
    assert 'Random forest' in str(client.inputs[0]['input']) and '0.78' in result['plan']['answer'] and len(client.inputs) == 1


@pytest.mark.parametrize('goal,period', [('Predict whether a customer defaults within 90 days', 'within 90 days'), ('Who will leave next quarter?', 'next quarter'), ('12-month default risk', '12-month'), ('Which customers over 60 default?', None), ('Predict LoanDefault', None)])
def test_a_time_frame_in_the_goal_is_always_pointed_out(goal, period):
    wf = state(); client = Mock(); result = ask(wf, 'define', goal, client=client)
    assert (period in result['caution'] and 'finish?' in result['caution']) if period else result['caution'] is None
    assert ('time_frame_in_request' in client.inputs[0]['input'][0]['content']) is bool(period)
