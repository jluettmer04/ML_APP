import copy
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from src.state import WorkflowState
from src.dataio import schema_for
from src.agent import ask, FINAL_PROPERTIES, validate_output, context_key
from src.tools import read_tool, run_sql, validate_sql
from src.problem import validate_problem


def state():
    f=pd.DataFrame({'opaque-ref':[f'PRIVATE-{i}' for i in range(30)],'cash_17':np.arange(30)*1.25,'zone odd':['PRIVATE_ZONE_A','PRIVATE_ZONE_B']*15,'finish?':['yes']*8+['no']*22})
    wf=WorkflowState();wf.set_source('not_sent.csv',b'fixture');wf.confirm_upload(f,schema_for(f),'fixture','Auto');return wf


def plan():
    return dict(suggestion='Review this analysis plan',reason=['The target has suitable variation.','Confirm which event matters to the decision.'],answer='The profile supports reviewing this task.',action='problem',task='Classification',target='finish?',event='class_2',leakage=[],inspect_columns=[],remove_duplicates=False,features=[],facts=[{'tool_index':0,'path':'rows'}],sql=None)


class Mock:
    def __init__(self,proposal=None):
        self.inputs=[];self.proposal=proposal or plan();self.responses=SimpleNamespace(create=self.create)
    def create(self,**kwargs):
        self.inputs.append(copy.deepcopy(kwargs))
        if len(self.inputs)==1:
            name,args='dataset_profile',{}
        else: name,args='present_proposal',self.proposal
        return SimpleNamespace(output=[SimpleNamespace(type='function_call',name=name,arguments=json.dumps(args),call_id=str(len(self.inputs)))])


def test_mock_client_calls_tools_and_no_record_values_leave():
    wf=state();client=Mock(); result=ask(wf,'define','Predict the outcome',client=client)
    assert not result.get('notice') and not result['validation_errors']
    assert result['facts'][0]['value']==30
    sent=str(client.inputs)
    assert 'PRIVATE-' not in sent and 'PRIVATE_ZONE_A' not in sent and 'not_sent.csv' not in sent
    assert 'yes' not in json.dumps(client.inputs[1]['input'][-1])
    assert wf.problem is None and wf.completed==['upload']
    assert ask(wf,'define','Predict the outcome',client=client) is result and len(client.inputs)==2


def test_unverified_quantities_rejected_and_budget_limited():
    wf=state();client=Mock({**plan(),'answer':'There are 999 defaults.'})
    assert ask(wf,'define','Predict the outcome',client=client).get('notice')
    wf.agent_calls=24;client=Mock()
    assert 'limit' in ask(wf,'define','Different question',client=client)['notice'] and not client.inputs


def test_api_failure_no_key_and_no_automatic_calls(monkeypatch):
    wf=state();monkeypatch.setattr('src.agent.configured_client',lambda:(None,'unused'))
    assert 'manual' in ask(wf,'define','Predict')['notice']
    class Failure:
        responses=SimpleNamespace(create=lambda **kwargs: (_ for _ in ()).throw(RuntimeError('PRIVATE_API_ERROR')))
    result=ask(wf,'define','Predict',client=Failure())
    assert 'PRIVATE_API_ERROR' not in str(result)


def test_identifiers_in_question_are_not_forwarded():
    client=Mock()
    with pytest.raises(ValueError): ask(state(),'define','Inspect PRIVATE-12',client=client)
    assert not client.inputs


def test_problem_validation_and_invalidation():
    wf=state();p={'task':'Classification','target':'finish?','event':'class_2','leakage':[]}
    assert not validate_problem(wf,p)
    wf.complete('inspect');wf.complete('explore');wf.confirm_problem(p)
    assert wf.is_unlocked('prepare')
    wf.trained_results={'old':'model'};wf.update_problem_draft(target='cash_17')
    assert wf.trained_results=={} and not wf.is_complete('define')
    assert validate_problem(wf,{**p,'target':'missing'})
    assert not validate_problem(wf,{'task':'Clustering','target':None,'event':None,'leakage':[]})


@pytest.mark.parametrize('sql',[
 'SELECT 1; SELECT 2', 'COPY dataset TO \'x.csv\'', 'DELETE FROM dataset',
 "SELECT * FROM read_csv('/etc/passwd')", 'SELECT * FROM range(1000000000)',
 'SELECT * FROM duckdb_settings()', "SELECT current_setting('access_mode')", 'INSTALL httpfs',
 'WITH x AS (DELETE FROM dataset RETURNING *) SELECT * FROM x', 'SELECT * FROM other_table',
 'SELECT repeat(\'a\',1000000000)', 'SELECT * INTO x FROM dataset',
])
def test_sql_rejects_unsafe_statements(sql):
    with pytest.raises(Exception): validate_sql(sql)


def test_sql_calculates_and_is_local_only():
    f=pd.DataFrame({'cash odd':[1.,3.,6.],'area':['a','a','b']})
    result,truncated=run_sql(f,'SELECT area, AVG("cash odd") AS average FROM dataset GROUP BY area ORDER BY area')
    assert result.average.tolist()==[2.,6.] and not truncated
    wf=state();client=Mock({**plan(),'sql':{'query':'SELECT AVG("cash_17") AS average FROM dataset','chart':'table','x':None,'y':None}})
    result=ask(wf,'define','Calculate an average',client=client)
    assert 'sql_result' in result and len(client.inputs)==2
    assert 'sql_result' not in str(client.inputs)


def test_sql_timeout_and_row_cap():
    f=pd.DataFrame({'a':range(2000)})
    result,truncated=run_sql(f,'SELECT * FROM dataset');assert len(result)==1000 and truncated
    with pytest.raises(ValueError,match='time limit'):
        run_sql(f,'SELECT count(*) FROM dataset a CROSS JOIN dataset b CROSS JOIN dataset c',timeout=.01)


def test_invalid_prose_is_repaired_before_display():
    class Repair(Mock):
        def create(self,**kwargs):
            if len(self.inputs)==1: self.proposal={**plan(),'answer':'There are two classes.'}
            elif len(self.inputs)==2: self.proposal=plan()
            return super().create(**kwargs)
    wf=state();client=Repair();result=ask(wf,'define','Propose a task',client=client)
    assert 'plan' in result and len(client.inputs)==3
    assert 'verification_failed' in str(client.inputs[2])


def test_context_changes_and_gate_protect_confirmed_work():
    wf=state();before=context_key(wf,'define');wf.set_goal('Different objective')
    assert context_key(wf,'define')!=before
    with pytest.raises(ValueError): wf.confirm_problem({'task':'Classification','target':'finish?','event':'class_2','leakage':[]})
    assert wf.problem is None


def test_accept_is_explicit_and_noop_confirmation_preserves_models():
    wf=state();wf.complete('inspect');wf.complete('explore')
    from src.agent_ui import apply_proposal
    answer=ask(wf,'define','Propose a task',client=Mock())
    assert wf.problem_draft=={}
    apply_proposal(wf,'define',answer)
    assert wf.problem is None and wf.problem_draft['target']=='finish?'
    wf.confirm_problem(wf.problem_draft);wf.trained_results={'old':'fit'}
    wf.confirm_problem(wf.problem_draft)
    assert wf.trained_results=={'old':'fit'} and wf.problem['event_value']=='yes'


def test_manual_define_flow_and_navigation(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    monkeypatch.setattr('src.agent.configured_client',lambda:(None,'offline'))
    wf=state();wf.complete('inspect');wf.complete('explore')
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run();at.session_state.wf=wf
    at.switch_page('app_pages/04_problem.py').run();assert not at.exception
    at.text_area(key='problem_goal_widget').set_value('Predict the outcome').run()
    at.button(key='agent_plan_define').click().run()
    assert any('manual' in info.value.lower() for info in at.info)
    at.selectbox(key='problem_manual_target').select('finish?').run()
    at.selectbox(key='problem_manual_event').select('class_2').run()
    next(b for b in at.button if b.label=='Confirm problem and continue').click().run()
    assert not at.exception and at.session_state.wf.is_complete('define')
    assert at.session_state.wf.problem['event_value']=='yes'
    at.switch_page('app_pages/00_home.py').run();at.switch_page('app_pages/04_problem.py').run()
    assert at.session_state.wf.is_complete('define')


def test_rendering_never_calls_openai(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    def forbidden(): raise AssertionError('A rerun tried to initialize OpenAI')
    monkeypatch.setattr('src.agent.configured_client',forbidden)
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run().run()
    assert not at.exception


def test_all_read_tools_return_summaries_without_records():
    wf=state()
    for name,args in [('dataset_profile',{}),('column_profile',{'column':'opaque-ref'}),('quality_findings',{}),('correlations',{}),('compare_by_outcome',{'outcome':'finish?','column':'cash_17'}),('workflow_status',{})]:
        result=json.dumps(read_tool(wf,name,args),allow_nan=False)
        assert 'PRIVATE-' not in result and 'PRIVATE_ZONE' not in result
    assert read_tool(wf,'compare_by_outcome',{'outcome':'opaque-ref','column':'cash_17'})['available'] is False


def test_fact_references_and_column_names_with_numbers():
    wf=state();trace=[{'tool':'dataset_profile','result':read_tool(wf,'dataset_profile',{})}]
    p={**plan(),'answer':'Review CASH_17 as an input.','facts':[{'tool_index':0,'path':'/columns/0/type'}]}
    assert validate_output(wf,p,trace,'define')['facts'][0]['value']=='Identifier'
    p['facts']=[{'tool_index':0,'path':'missing/path'}]
    with pytest.raises(KeyError): validate_output(wf,p,trace,'define')


def test_local_sql_manual_fallback_without_openai(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    monkeypatch.setattr('src.agent.configured_client',lambda:(_ for _ in ()).throw(AssertionError('Must stay offline')))
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run()
    at.session_state.wf=state();at.run()
    at.text_area(key='manual_sql_query').set_value('SELECT AVG("cash_17") AS average FROM dataset')
    next(b for b in at.button if b.label=='Run local query').click().run()
    assert not at.exception
    assert at.session_state.wf.agent_manual_sql['result'].iloc[0,0]==18.125
