"""Technical problem validation; no inferred business decision is authoritative."""
import pandas as pd
from src.tools import levels, roles

TASKS=['Classification','Regression','Clustering']


def validate_problem(wf, proposal):
    f=wf.analysis_df; errors=[]
    task=proposal.get('task');target=proposal.get('target'); event=proposal.get('event')
    if task not in TASKS: return ['Choose classification, regression or clustering.']
    if task=='Clustering':
        if target is not None: errors.append('Clustering does not use a target.')
    if task!='Classification' and event is not None: errors.append('Choose an event only for classification.')
    if task!='Clustering' and target not in f: errors.append('Choose a target present in the reviewed data.')
    elif task!='Clustering' and roles(wf).get(target) in ('Identifier','Ignore'): errors.append('A reference or ignored column cannot be the target.')
    elif task!='Clustering':
        s=f[target].dropna()
        if task=='Classification':
            if not 2<=s.nunique()<=10: errors.append('Classification needs between two and ten distinct classes.')
            elif s.value_counts().min()<2: errors.append('Each class needs at least two observations.')
            if s.nunique()==2 and event not in levels(wf,target): errors.append('Choose the event to catch.')
        elif not pd.api.types.is_numeric_dtype(s) or s.nunique()<=15: errors.append('Regression needs a numeric target with more than fifteen distinct values.')
    leakage=proposal.get('leakage',[])
    if not isinstance(leakage,list) or any(c not in f or c==target for c in leakage): errors.append('Possible leakage columns must exist and differ from the target.')
    usable=[c for c in f if c!=target and c not in leakage and roles(wf).get(c) not in ('Identifier','Ignore') and f[c].nunique()>1]
    if not usable: errors.append('Keep at least one varying input column.')
    return errors
