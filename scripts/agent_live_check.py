"""Explicitly invoked live proof. Never displays configuration or exception bodies."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.state import WorkflowState
from src.dataio import schema_for
from src.agent import ask
from src.tools import levels


def fixtures():
    rng=np.random.default_rng(42);n=120
    base={'in-flow / q7':rng.normal(5000,800,n),'area::Ω':rng.choice(['East','West','North'],n),'burden [%]?':rng.uniform(.05,.8,n)}
    binary=pd.DataFrame({**base,'next-cycle ⚑':np.where(rng.random(n)<.24,'Yes','No')})
    numeric=pd.DataFrame({**base,'settlement € / future':rng.normal(18000,2000,n)})
    cluster=pd.DataFrame({'axis α / signal':rng.normal(size=n),'axis β ?':rng.normal(size=n),'axis γ #':rng.normal(size=n)})
    return [(binary,'Predict next-cycle ⚑ and focus on the less common event.'),(numeric,'Estimate settlement € / future from the other available fields.'),(cluster,'Group these records by similarity; there is no outcome to predict.')]


def run(selected=None):
    out=json.loads(Path('docs/agent_live_results.json').read_text()) if selected else []
    evidence=json.loads(Path('docs/agent_live_evidence.json').read_text()) if selected else []
    for index,(frame,goal) in enumerate(fixtures(),1):
        if selected and index not in selected: continue
        wf=WorkflowState();wf.set_source('generated.csv',frame.to_csv(index=False).encode());wf.confirm_upload(frame,schema_for(frame),'live-generated-'+str(index),'Auto');wf.complete('inspect');wf.complete('explore');wf.set_goal(goal)
        answer=ask(wf,'define',goal)
        if answer.get('notice'):
            record={'case':index,'notice':answer['notice'],'calls':wf.agent_calls,'error_kind':answer.get('error_kind'),'error_detail':answer.get('error_detail'),'verification_errors':answer.get('verification_errors')}
        else:
            p=answer['plan'];mapping=levels(wf,p['target']) if p['target'] else {}
            record={'case':index,'task':p['task'],'target':p['target'],'event':str(mapping.get(p['event'])) if p['event'] else None,'reason':p['reason'],'leakage':p['leakage'],'validation_errors':answer['validation_errors'],'tools':[t['tool'] for t in answer['trace']],'calls':wf.agent_calls}
        if selected: out[index-1]=record
        else: out.append(record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        entry={'case':index,'goal':goal,'answer':{key:value for key,value in answer.items() if key!='sql_result'}}
        if selected: evidence[index-1]=entry
        else: evidence.append(entry)
    Path('docs/agent_live_results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    Path('docs/agent_live_evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':run([int(sys.argv[1])] if len(sys.argv)>1 else None)
