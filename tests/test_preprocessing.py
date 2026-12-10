"""Preparation safeguards: split reservation, training boundary, and unfitted plans."""
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from src.state import WorkflowState
from src.dataio import schema_for


def workflow(kind='mixed',n=100,p=4):
    rng=np.random.default_rng(42)
    f=pd.DataFrame({f'input {i} ?':rng.normal(size=n) for i in range(p)})
    if kind in ('mixed','categories'):
        if kind=='categories':f=pd.DataFrame({f'code {i} Ω':rng.choice(['a','b','c'],n) for i in range(p)})
        f['area Ω']=pd.Series(rng.choice(['East','West'],n),dtype='category')
    f['result !']=rng.choice(['yes','no'],n)
    wf=WorkflowState();wf.set_source('generated.csv',f.to_csv(index=False).encode());wf.confirm_upload(f,schema_for(f),'fixture','Auto');wf.complete('inspect');wf.complete('explore');wf.confirm_problem({'task':'Classification','target':'result !','event':'class_1','leakage':[]})
    return wf


def test_split_before_any_fit_and_reserved_once(monkeypatch):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler,OneHotEncoder
    def forbidden(*a,**k):raise AssertionError('Prepare must not fit')
    for cls in (SimpleImputer,StandardScaler,OneHotEncoder):monkeypatch.setattr(cls,'fit',forbidden)
    wf=workflow();wf.create_split('Random',None)
    first=wf.split_indices
    assert len(first['train'])==80 and len(first['test'])==20
    wf.create_split('Random',None);assert wf.split_indices is first
    wf.confirm_preparation(list(wf.analysis_df.columns.drop('result !')))
    assert wf.is_complete('prepare') and not hasattr(wf.preprocessing.named_steps['preprocess'],'transformers_')
    assert set(first['train']).isdisjoint(first['test'])


def test_missing_targets_removed_training_only_imputation_and_unseen_categories():
    from src.preprocessing import build_pipeline
    wf=workflow();wf.typed_df.loc[:9,'result !']=pd.NA
    wf.create_split('Random',None)
    assert wf.split_indices['dropped_target']==10
    assert len(wf.analysis_df)==72 and wf.analysis_df['result !'].notna().all()
    train=wf.analysis_df.copy();train['input 0 ?']=pd.Series([pd.NA]+list(range(1,len(train))),index=train.index,dtype='Float64')
    train['area Ω']=pd.Series(['a',None]+['b']*(len(train)-2),index=train.index,dtype='category')
    p=build_pipeline(train,['input 0 ?','area Ω'],wf.column_types)
    # Only this test fits a cloned preparation plan; production Prepare never fits it.
    p.fit(train)
    imp=p.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute']
    assert imp.statistics_[0]==train['input 0 ?'].median()
    test=pd.DataFrame({'input 0 ?':pd.Series([pd.NA,1e12],dtype='Float64'),'area Ω':pd.Categorical(['unseen','a'])})
    before=imp.statistics_.copy();assert p.transform(test).shape[0]==2
    np.testing.assert_array_equal(imp.statistics_,before)


@pytest.mark.parametrize('kind,n,p',[('numbers',100,4),('categories',100,4),('mixed',100,60),('mixed',30000,25)])
def test_prepare_supported_shapes(kind,n,p):
    wf=workflow(kind,n,p);wf.create_split('Random',None)
    columns=[c for c in wf.analysis_df if c!='result !'];wf.confirm_preparation(columns)
    assert wf.preprocessing is not None and len(wf.analysis_df)==int(n*.8)


def test_all_tools_and_sql_use_training_rows_and_stale_answers_hidden():
    from src.tools import read_tool,run_sql
    from src.agent import context_key
    wf=workflow();before=context_key(wf,'explore');wf.create_split('Random',None)
    assert context_key(wf,'explore')!=before
    assert read_tool(wf,'dataset_profile',{})['rows']==80
    assert read_tool(wf,'column_profile',{'column':'input 0 ?'})['populated']==80
    result,_=run_sql(wf.analysis_df,'SELECT count(*) AS n FROM dataset');assert result.n.iloc[0]==80
    train=wf.split_indices['train'];test=wf.split_indices['test']
    wf.typed_df.loc[wf.typed_df.index[test],'input 0 ?']=99999999
    assert wf.analysis_df['input 0 ?'].max()<99999999


def test_leakage_check_uses_only_training_values():
    wf=workflow();wf.create_split('Random',None)
    wf.typed_df['signal']=np.random.default_rng(6).normal(size=100)
    wf.column_types.loc[len(wf.column_types)]=['signal','Number','Number',0,100]
    train=wf.split_indices['train'];test=wf.split_indices['test']
    wf.typed_df.loc[train,'signal']=(wf.typed_df.loc[train,'result !'].astype(str)=='yes').astype(float)
    wf.typed_df.loc[test,'signal']=0.5
    from src.preprocessing import leakage_findings
    flags=leakage_findings(wf.analysis_df,wf.problem,['signal'])
    assert flags and flags[0]['column']=='signal' and flags[0]['rows']==80
    original=flags.copy();wf.typed_df.loc[test,'signal']=1e9
    assert leakage_findings(wf.analysis_df,wf.problem,['signal'])==original


def test_date_split_and_clustering_no_holdout():
    wf=workflow();wf.typed_df['when Ω']=pd.date_range('2024-01-01',periods=100)
    wf.column_types.loc[len(wf.column_types)]=['when Ω','Date','Date',0,100]
    wf.create_split('Date','when Ω')
    assert wf.analysis_df['when Ω'].max()<wf.reviewed_df.iloc[wf.split_indices['test']]['when Ω'].min()
    wf=workflow();wf.confirm_problem({'task':'Clustering','target':None,'event':None,'leakage':[]})
    wf.create_split('Random',None)
    assert wf.split_indices['test']==[] and len(wf.analysis_df)==100


def test_sensitive_columns_default_off_and_explicit_choices_preserved():
    from src.preprocessing import preparation_recommendations
    wf=workflow();wf.typed_df['age in years']=np.arange(100)+20
    wf.column_types.loc[len(wf.column_types)]=['age in years','Number','Number',0,100]
    rows=preparation_recommendations(wf)
    age=next(r for r in rows if r['Column']=='age in years')
    assert not age['Use'] and age['Sensitive']


def test_prepare_page_manual_flow_no_key_and_navigation(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    monkeypatch.setattr('src.agent.configured_client',lambda:(None,'offline'))
    wf=workflow()
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run();at.session_state.wf=wf
    at.switch_page('app_pages/05_prepare.py').run();assert not at.exception
    next(b for b in at.button if b.label=='Create training split').click().run();assert not at.exception
    split=at.session_state.wf.split_indices.copy()
    next(b for b in at.button if b.label=='Confirm and continue').click().run()
    assert not at.exception and at.session_state.wf.is_complete('prepare')
    at.switch_page('app_pages/00_home.py').run();at.switch_page('app_pages/05_prepare.py').run()
    assert at.session_state.wf.split_indices==split and at.session_state.wf.is_complete('prepare')


def test_upstream_warning_defers_mutation_and_cancel_preserves_split():
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    wf=workflow();wf.set_goal('Predict an outcome');wf.confirm_problem({'task':'Classification','target':'result !','event':'class_1','leakage':[]});wf.create_split()
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run();at.session_state.wf=wf
    at.switch_page('app_pages/04_problem.py').run()
    at.text_input(key='problem_goal_widget').set_value('A changed goal'); at.button(key='agent_plan_define').click().run()
    assert at.session_state.wf.problem_goal=='Predict an outcome' and at.session_state.wf.split_indices is not None
    next(b for b in at.button if b.label=='Keep current analysis').click().run()
    assert at.session_state.wf.problem_goal=='Predict an outcome' and at.session_state.wf.split_indices is not None
    at.text_input(key='problem_goal_widget').set_value('A changed goal'); at.button(key='agent_plan_define').click().run()
    next(b for b in at.button if b.label=='Apply change and reset later work').click().run()
    assert at.session_state.wf.problem_goal=='A changed goal' and at.session_state.wf.split_indices is None


def test_all_empty_nullable_and_category_features_and_training_statistics():
    from src.preprocessing import build_pipeline
    wf=workflow();wf.create_split()
    # Extreme values in held-out rows must not influence fitted training medians.
    test=wf.split_indices['test'];wf.typed_df.loc[test,'input 0 ?']=1e12
    train=wf.analysis_df.copy();train['empty category']=pd.Categorical([None]*len(train))
    train['empty number']=pd.Series([pd.NA]*len(train),index=train.index,dtype='Int64')
    schema=pd.concat([wf.column_types,pd.DataFrame({'Column':['empty category','empty number'],'Use as':['Category','Number']})],ignore_index=True)
    features=['input 0 ?','empty number','empty category'];pipeline=build_pipeline(train,features,schema)
    pipeline.fit(train)
    num=pipeline.named_steps['preprocess'].named_transformers_['numeric']
    assert num.named_steps['impute'].statistics_[0]==train['input 0 ?'].median()
    assert num.named_steps['impute'].statistics_[0]!=1e12
    assert pipeline.transform(train).shape[0]==80


def test_time_ties_stay_together_and_bad_splits_fail_atomically():
    wf=workflow();wf.typed_df['when']=pd.to_datetime(['2024-01-01']*75+['2024-02-01']*25)
    wf.column_types.loc[len(wf.column_types)]=['when','Date','Date',0,2]
    wf.create_split('Date','when')
    assert len(wf.split_indices['train'])==75
    wf=workflow();wf.typed_df['result !']=pd.NA
    with pytest.raises(ValueError):wf.create_split()
    assert wf.split_indices is None and wf.preprocessing is None


def test_mock_agent_proposes_each_prepare_input_without_applying():
    import json
    from types import SimpleNamespace
    from src.agent import ask
    from src.preprocessing import preparation_recommendations
    from src.agent_ui import apply_proposal
    from test_agent import Mock,plan
    wf=workflow();wf.typed_df['gender ?']=pd.Categorical(['a','b']*50)
    wf.column_types.loc[len(wf.column_types)]=['gender ?','Category','Category',0,2]
    proposal={**plan(),'action':'prepare','task':None,'target':None,'event':None,
      'features':[{'column':r['Column'],'use':r['Use'],'reason':'Sensitive attribute; review fairness before use.' if r['Sensitive'] else 'Review availability at decision time.'} for r in preparation_recommendations(wf) if r['Column']!='result !']}
    class PrepareMock(Mock):
        def create(self,**kwargs):
            if len(self.inputs)==1:
                self.inputs.append(kwargs)
                return SimpleNamespace(output=[SimpleNamespace(type='function_call',name='preparation_plan',arguments='{}',call_id='prepare')])
            return super().create(**kwargs)
    client=PrepareMock(proposal);result=ask(wf,'prepare','Propose input choices',client=client)
    assert 'plan' in result and not wf.prepare_draft and wf.split_indices is None
    apply_proposal(wf,'prepare',result)
    assert wf.prepare_draft['choices']['gender ?'] is False and wf.split_indices is None
    assert len(client.inputs)==1


@pytest.mark.parametrize('name,expected',[('Age',True),('customer_age',True),('age in years',True),('MaritalStatus',True),('PoliticalPartyMem',True),('Gender',True),('home_age',False),('AccountAge',False),('Average',False),('Sussex',False),('CardTenure',False),('HouseholdSize',False)])
def test_sensitive_names_in_any_spelling(name,expected):
    from src.preprocessing import name_words,is_sensitive
    assert is_sensitive(name_words(name)) is expected
