"""Plain JSON-safe summaries for future agent tools; no estimators or row-level outputs."""
import json
import math
import numpy as np


def _plain(value):
    if isinstance(value,dict):return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(v) for v in value]
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float):return value if math.isfinite(value) else None
    if value is None or isinstance(value,(str,int,bool)):return value
    return str(value)


def results_summary(wf):
    models=[]
    fields=('status','label','reason','metric','mean','se','fold_scores','params','scores','simplicity','tuning_rows','training_rows','combinations','importance','k','inertia','silhouette')
    for key,record in wf.trained_results.items():models.append({'key':key,**{k:record[k] for k in fields if k in record}})
    summary={'training':{'source':'training_only','models':models},'chosen_model':wf.chosen_model,'cutoff':{'value':wf.cutoff,'costs':wf.costs,'analysis':wf.cutoff_result,'fixed':wf.is_complete('cutoff')},'final_test':{k:v for k,v in wf.test_result.items() if k not in ('curves','points')} if isinstance(wf.test_result,dict) else wf.test_result}
    if wf.problem and wf.problem['task']=='Clustering' and wf.chosen_model:
        # Aggregate numeric group profiles only; never export category labels or record assignments.
        from src.training import cluster_profiles
        roles=dict(zip(wf.column_types.Column,wf.column_types['Use as']))
        profiles=cluster_profiles(wf,wf.chosen_model)
        allowed={'Group','Rows'}|{c+' · mean' for c in wf.selected_features if roles.get(c) not in ('Identifier','Ignore')}
        summary['clustering_profiles']=[{k:v for k,v in row.items() if k in allowed} for row in profiles]
        import pandas as pd
        frame=wf.analysis_df;labels=wf.trained_results[wf.chosen_model]['labels']
        for c in wf.selected_features:
            if roles.get(c) in ('Identifier','Ignore') or pd.api.types.is_numeric_dtype(frame[c]):continue
            levels=frame[c].value_counts().head(20).index
            for profile in summary['clustering_profiles']:
                values=frame.iloc[np.flatnonzero(labels==profile['Group']-1)][c]
                profile[c+' · anonymous category shares']=[{'category':f'category_{i+1}','count':int(values.eq(value).sum()),'share':float(values.eq(value).sum()/len(values))} for i,value in enumerate(levels)]
    return _plain(summary)


def results_json(wf):
    return json.dumps(results_summary(wf),ensure_ascii=False,allow_nan=False,indent=2)

# Small focused adapters allow later agent integration without importing UI code.
def training_summary(wf):return results_summary(wf)['training']
def comparison_summary(wf):return {'chosen_model':wf.chosen_model,'training':training_summary(wf)}
def cutoff_summary(wf):return results_summary(wf)['cutoff']
def test_summary(wf):return results_summary(wf)['final_test']

test_summary.__test__=False
