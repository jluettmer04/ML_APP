import numpy as np
import pandas as pd
import pytest
from src.eda import *
from src.dataio import schema_for
from src.state import WorkflowState
from streamlit.testing.v1 import AppTest
from pathlib import Path

@pytest.mark.parametrize('kind', ['numbers','categories','wide',pytest.param('large',marks=pytest.mark.slow),pytest.param('wide_large',marks=pytest.mark.slow)])
def test_supported_shapes(kind):
    rng=np.random.default_rng(42)
    f=pd.DataFrame(rng.normal(size=(45000 if kind in ('large','wide_large') else 60,60 if kind in ('wide','wide_large') else 3)))
    f.columns=[f'field_{i}' for i in range(len(f.columns))]
    if kind=='categories': f=f.map(lambda v:'A' if v>0 else 'B').astype('category')
    assert 3 <= len(findings(f)) <= 5
    corr,pairs=correlations(f); assert len(corr)<=15
    assert one_variable(f,f.columns[0])
    fig,note=two_variables(f,*f.columns[:2]); assert fig
    if kind in ('large','wide_large'): assert len(fig.data[0].x)<=5000 and '5,000' in note

def test_audit_real_problems_and_explicit_actions():
    f=pd.DataFrame({'ref':[f'R{i}' for i in range(20)],'constant':[1]*20,'empty':[None]*15+[2]*5,'text':[str(i) for i in range(20)],'value':range(20)})
    s=schema_for(f);s.loc[s.Column=='text','Use as']='Text'
    issues=audit(f,s)
    assert {'Reference code','Constant column','Many missing values','Numbers stored as text'} <= {i['kind'] for i in issues}
    original=f.copy(); view=reviewed_frame(f,{'constant':'Exclude'})
    assert 'constant' not in view and f.equals(original)
    d=pd.DataFrame({'a':[1,1,2],'b':[1,2,3]})
    assert len(reviewed_frame(d,{'b':'Exclude'},'Remove'))==3

def test_categorical_pairs_and_correlation():
    f=pd.DataFrame({'a':['x','x','y'],'b':['z','w','z']})
    assert two_variables(f,'a','b')[0].data[0].type=='heatmap'
    f=pd.DataFrame({'a':range(20),'b':np.arange(20)*2,'c':[1]*20})
    assert correlations(f)[1][0][2] == pytest.approx(1)

def test_decisions_and_pages_persist_and_gate():
    f=pd.DataFrame({'a':range(20),'b':[1]*20})
    wf=WorkflowState();wf.set_source('test.csv',b'example');wf.confirm_upload(f,schema_for(f),'x','Auto')
    wf.decide_inspect('b','Exclude');assert not wf.is_unlocked('explore')
    wf.complete('inspect');assert list(wf.analysis_df)==['a'] and 'b' in wf.typed_df
    wf.complete('explore');wf.decide_inspect('b','Keep');assert not wf.is_complete('explore')
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run()
    at.session_state.wf=wf;at.switch_page('app_pages/02_inspect.py').run();assert not at.exception
    next(b for b in at.button if b.label=='Confirm review and explore').click().run();assert not at.exception
    assert at.title[0].value=='What is in this data?'
    assert at.selectbox(key='explore_outcome').value is None
    at.switch_page('app_pages/00_home.py').run();at.switch_page('app_pages/03_explore.py').run();assert not at.exception

@pytest.mark.parametrize('kind', ['numbers','categories','wide',pytest.param('large',marks=pytest.mark.slow),pytest.param('wide_large',marks=pytest.mark.slow)])
def test_pages_with_supported_shapes(kind):
    rng=np.random.default_rng(4)
    f=pd.DataFrame(rng.normal(size=(45000 if kind in ('large','wide_large') else 80,60 if kind in ('wide','wide_large') else 3)))
    f.columns=[f'unknown_{i}' for i in range(len(f.columns))]
    if kind=='categories': f=f.map(lambda x:'First' if x>0 else 'Second').astype('category')
    wf=WorkflowState();wf.set_source('generated.csv',b'fixture');wf.confirm_upload(f,schema_for(f),'fixture','Auto')
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=60).run();at.session_state.wf=wf
    at.switch_page('app_pages/02_inspect.py').run();assert not at.exception
    next(b for b in at.button if b.label=='Confirm review and explore').click().run();assert not at.exception
    assert 3 <= len(findings(at.session_state.wf.analysis_df)) <= 5

def test_date_number_relationship_is_a_scatter():
    f=pd.DataFrame({'when':pd.date_range('2024-01-01',periods=10),'value':range(10)})
    assert two_variables(f,'when','value')[0].data[0].type=='scatter'
