"""The column explanation: one call, summaries only, real columns only, always with a caution note."""
import json
import pytest
from streamlit.testing.v1 import AppTest
from src import agent
from src.columns_guide import UNCLEAR, describe, stored
from test_agent import APP, Mock, state


def reply(**kw):
    row = lambda c, m, s='likely': {'column': c, 'meaning': m, 'confidence': s}
    return {'summary': 'Each row seems to describe one customer. The table probably covers 99999 clients.', 'columns': [row('cash_17', 'Cash amount of the customer.'), row('zone odd', 'Zone.', 'unsure'), row('finish?', 'Finished in 2031.'), row('made up', 'Not real.')], **kw}


def client(answer): return Mock(first=[('describe_columns', answer)] * 3)


def test_one_call_keeps_real_columns_and_drops_invented_numbers():
    wf = state(); c = client(reply()); out = describe(wf, client=c)
    assert describe(wf, client=c) is out is stored(wf) and len(c.inputs) == wf.agent_calls == 1
    assert out['summary'] == 'Each row seems to describe one customer.' and [r['Column'] for r in out['rows']] == ['opaque-ref', 'cash_17', 'zone odd', 'finish?']
    rows = {r['Column']: r for r in out['rows']}
    assert rows['cash_17']['How sure'] == 'Likely' and rows['zone odd']['How sure'] == 'Not sure'
    assert rows['finish?']['Probably means'] == rows['opaque-ref']['Probably means'] == UNCLEAR and rows['finish?']['How sure'] == 'Not sure'
    sent = str(c.inputs); assert 'PRIVATE-' not in sent and 'not_sent.csv' not in sent


@pytest.mark.parametrize('bad', [{}, {'summary': 'x', 'columns': [{}]}, {'summary': 3, 'columns': []}])
def test_odd_answers_never_break_the_page(bad):
    wf = state(); out = describe(wf, client=client(bad))
    assert ('notice' in out and stored(wf) is None) or all(r['Probably means'] == UNCLEAR for r in out['rows'])


def test_no_key_and_the_session_limit_give_a_plain_notice(monkeypatch):
    wf = state(); monkeypatch.setattr(agent, 'configured_client', lambda: (None, 'm')); assert 'notice' in describe(wf)
    wf.agent_calls = agent.SESSION_CALL_LIMIT; c = client(reply()); assert 'notice' in describe(wf, client=c) and not c.inputs


def test_a_click_explains_the_columns_with_a_warning_and_other_pages_show_it_again(monkeypatch):
    c = client(reply()); monkeypatch.setattr(agent, 'configured_client', lambda: (c, 'm'))
    at = AppTest.from_file(APP, default_timeout=60).run(); at.session_state.wf = state(); at.switch_page('app_pages/02_inspect.py').run()
    assert not c.inputs and not at.exception
    at.button(key='explain_columns').click().run(); assert not at.exception and len(c.inputs) == 1
    assert any('Please double-check' in w.value for w in at.warning) and any('Probably means' in d.value for d in at.dataframe)
    at.switch_page('app_pages/03_explore.py').run(); assert not at.exception
    at.session_state.wf.complete('inspect'); at.session_state.wf.complete('explore')
    at.switch_page('app_pages/04_problem.py').run(); assert not at.exception and any('Please double-check' in w.value for w in at.warning) and len(c.inputs) == 1
