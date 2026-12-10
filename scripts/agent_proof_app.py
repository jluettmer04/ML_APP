"""Replay saved, validated real API evidence against generated data for UI review.
Run with: streamlit run scripts/agent_proof_app.py --server.port 8502
This harness does not call OpenAI or alter the production entry point.
"""
import json
import runpy
import sys
from pathlib import Path
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.agent_live_check import fixtures
from src.state import WorkflowState
from src.dataio import schema_for
from src.agent import context_key

case=int(st.query_params.get('case','1'))
if 'wf' not in st.session_state:
    frame,goal=fixtures()[case-1]
    wf=WorkflowState();wf.set_source('generated.csv',frame.to_csv(index=False).encode())
    wf.confirm_upload(frame,schema_for(frame),'live-generated-'+str(case),'Auto')
    wf.complete('inspect');wf.complete('explore');wf.set_goal(goal)
    evidence=json.loads((ROOT/'docs/agent_live_evidence.json').read_text())[case-1]
    wf.agent_latest['define']={'context':context_key(wf,'define'),'answer':evidence['answer']}
    st.session_state.wf=wf
runpy.run_path(str(ROOT/'app.py'),run_name='__main__')
