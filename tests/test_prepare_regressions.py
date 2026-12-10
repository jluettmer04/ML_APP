"""Regression-first checks for the requested A1–A7 fixes."""
from pathlib import Path
from io import BytesIO
import time
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from src.state import WorkflowState
from src.dataio import schema_for,read_table,ReadOptions,build_typed_frame,role_errors
from src.eda import audit,findings
ROOT=Path(__file__).resolve().parents[1]

def state(frame):
    wf=WorkflowState();wf.set_source('unknown.csv',frame.to_csv(index=False).encode())
    wf.confirm_upload(frame,schema_for(frame),'fixture','Auto');return wf


def test_a1_ignore_never_reaches_analysis():
    f=pd.DataFrame({'ignored':['private']*12,'value':np.linspace(.1,1.7,12)})
    wf=state(f);s=wf.column_types.copy();s.loc[s.Column=='ignored','Use as']='Ignore'
    wf.confirm_upload(f,s,'changed','Auto')
    assert 'ignored' not in wf.analysis_df
    assert 'ignored' in wf.raw_df


def test_a2_recommendations_preselected_but_wait_for_confirmation():
    wf=state(pd.DataFrame({'ref':[f'R{i}' for i in range(20)],'flat':[7]*20,'varied':np.linspace(.3,2.9,20)}))
    at=AppTest.from_file(str(ROOT/'app.py')).run();at.session_state.wf=wf
    at.switch_page('app_pages/02_inspect.py').run()
    decisions=[s for s in at.selectbox if s.label=='Your decision']
    assert decisions and all(s.value=='Exclude' for s in decisions)
    assert 'flat' in at.session_state.wf.analysis_df
    next(b for b in at.button if b.label=='Confirm review and explore').click().run()
    assert list(at.session_state.wf.analysis_df)==['varied']


def test_a2_binary_text_is_not_a_problem_and_ids_not_findings_or_defaults():
    f=pd.DataFrame({'opaque':[f'REF-{i}' for i in range(20)],'switch':['0','1']*10,'value':np.linspace(.1,3.7,20)})
    s=schema_for(f);s.loc[s.Column=='switch','Use as']='Text'
    assert not any(i['column']=='switch' for i in audit(f,s))
    wf=state(f);wf.complete('inspect');wf.complete('explore')
    at=AppTest.from_file(str(ROOT/'app.py')).run();at.session_state.wf=wf;at.switch_page('app_pages/03_explore.py').run()
    assert at.selectbox(key='explore_one').value!='opaque'
    assert not any('opaque' in str(x) for x in findings(wf.analysis_df,wf.column_types))


def test_a3_leading_zero_comma_is_decimal_and_ambiguous_requires_choice():
    f=pd.DataFrame({'unusual':['0,125','0,250','0,375']})
    assert build_typed_frame(f,schema_for(f)).iloc[:,0].tolist()==[.125,.25,.375]
    ambiguous=pd.DataFrame({'unusual':['1,234','2,345','3,456']})
    s=schema_for(ambiguous)
    assert any('decimal' in e.lower() for e in role_errors(ambiguous,s))
    assert build_typed_frame(ambiguous,s,decimal=',').iloc[0,0]==1.234


def test_a4_upload_type_checks_and_table_cached(monkeypatch):
    from src import dataio
    f=pd.DataFrame(np.random.default_rng(3).normal(size=(30000,25)),columns=[f'column {i}' for i in range(25)])
    wf=WorkflowState();wf.set_source('large.csv',f.to_csv(index=False).encode())
    frame,_=read_table('large.csv',wf.source['data']);wf.upload_schema=schema_for(frame)
    first=wf.upload_preview(frame)
    monkeypatch.setattr(dataio,'role_errors',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Type checks repeated')))
    start=time.perf_counter();second=wf.upload_preview(frame)
    assert second[1] is first[1] and time.perf_counter()-start<1


def test_a5_legacy_excel_and_header_selection():
    import xlwt
    b=xlwt.Workbook();s=b.add_sheet('Ledger')
    for i,row in enumerate([['Quarterly export'],[],['field α','amount ?'],['a',1.25],['b',2.75]]):
        for j,value in enumerate(row):s.write(i,j,value)
    buf=BytesIO();b.save(buf)
    f,notes=read_table('old.xls',buf.getvalue(),ReadOptions(header_row=3))
    assert list(f)==['field α','amount ?'] and len(f)==2
    assert any('header' in n.lower() for n in notes)
    title=b'Report title\n\ncode;amount\nA;0,125\nB;0,250'
    f,notes=read_table('title.csv',title)
    assert list(f)==['code','amount'] and any('suggest' in n.lower() for n in notes)


def test_a6_small_integer_numeric_profile_asks_category_question():
    from src.tools import read_tool
    wf=state(pd.DataFrame({'level ?':list(range(1,6))*8,'amount':np.linspace(.3,5.9,40)}))
    profile=read_tool(wf,'column_profile',{'column':'level ?'})
    assert 'category' in profile['type_question'].lower()


def test_a7_no_row_count_finding_and_binary_outcome_rates():
    from src.eda import compare_outcome
    f=pd.DataFrame({'group':['a','a','b','b'],'result':['yes','no','yes','yes']})
    assert not any('observations and' in x for x in findings(f))
    fig,note=compare_outcome(f,'result','group','yes')
    assert fig.data[0].type=='bar' and list(fig.data[0].y)==[.5,1.]
    assert 'rate' in note.lower()
