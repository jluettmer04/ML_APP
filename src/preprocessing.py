"""Unfitted preprocessing plans and training-only risk checks."""
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


def as_numbers(frame):
    """Stateless conversion; nullable pandas values become sklearn's np.nan."""
    cols=[]
    for c in frame:
        s=frame[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            s=pd.to_datetime(s,utc=True).dt.as_unit('ns').astype('int64').astype(float)/1e9
            s=s.mask(frame[c].isna())
        cols.append(pd.to_numeric(s,errors='raise').to_numpy(dtype=float,na_value=np.nan))
    return np.column_stack(cols)


def as_categories(frame):
    return frame.astype('string').to_numpy(dtype=object,na_value=np.nan)


def build_pipeline(frame,features,schema):
    if not features or len(set(features))!=len(features) or any(c not in frame for c in features):
        raise ValueError('Choose at least one available input column.')
    roles=dict(zip(schema.Column,schema['Use as']))
    numeric=[c for c in features if roles.get(c)=='Number' or pd.api.types.is_datetime64_any_dtype(frame[c])]
    categorical=[c for c in features if c not in numeric]
    transforms=[]
    if numeric:
        transforms.append(('numeric',Pipeline([
            ('normalize',FunctionTransformer(as_numbers,feature_names_out='one-to-one')),
            ('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
            ('scale',StandardScaler()),
        ]),numeric))
    if categorical:
        transforms.append(('category',Pipeline([
            ('normalize',FunctionTransformer(as_categories,feature_names_out='one-to-one')),
            ('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),
            ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=True,min_frequency=.01,max_categories=100)),
        ]),categorical))
    return Pipeline([('preprocess',ColumnTransformer(transforms,remainder='drop',sparse_threshold=1.0))])


def ordered_dates(frame,schema):
    roles=dict(zip(schema.Column,schema['Use as']))
    dates=[c for c in frame if roles.get(c)=='Date' and frame[c].notna().all() and frame[c].nunique()>3 and (frame[c].is_monotonic_increasing or frame[c].is_monotonic_decreasing)]
    return dates or [c for c in frame if roles.get(c)!='Ignore' and is_year(frame,c)]


def is_year(frame,column):
    """A column of calendar years, with the rows already sorted by it: records over time."""
    s=frame[column]
    if not any(w in ('year','yr','years') for w in name_words(column)) or not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or s.isna().any():return False
    return bool(s.nunique()>3 and s.between(1800,2100).all() and (s.astype(float)%1==0).all() and (s.is_monotonic_increasing or s.is_monotonic_decreasing))


def make_split(frame,problem,strategy,date_column,random_state):
    positions=np.arange(len(frame))
    target=problem.get('target')
    if problem['task']=='Clustering':
        return {'train':positions.tolist(),'test':[],'strategy':'Clustering','date_column':None,'dropped_target':0,'random_state':random_state}
    eligible=positions[frame[target].notna().to_numpy()]
    if len(eligible)<5: raise ValueError('Keep at least five rows with a target before reserving a test set.')
    if strategy=='Date':
        if date_column not in frame or not (pd.api.types.is_datetime64_any_dtype(frame[date_column]) or is_year(frame,date_column)):
            raise ValueError('Choose a confirmed date column for a time split.')
        dates=frame.iloc[eligible][date_column]
        if dates.isna().any(): raise ValueError('Some split dates are empty. Correct them or use a random split.')
        # Use positional indices even when original row labels repeat or are not sequential.
        ordered=eligible[np.argsort(dates.to_numpy(),kind='stable')]
        cut=int(len(ordered)*.8)
        boundary=frame.iloc[ordered[cut]][date_column]
        earlier=frame.iloc[ordered][date_column].lt(boundary).to_numpy()
        train=ordered[earlier].tolist();test=ordered[~earlier].tolist()
        if not train or not test: raise ValueError('Dates do not provide a usable earlier/later split. Choose another date or a random split.')
    elif strategy=='Random':
        stratify=frame.iloc[eligible][target].astype(str) if problem['task']=='Classification' else None
        try: train,test=train_test_split(eligible,test_size=.2,random_state=random_state,stratify=stratify)
        except ValueError as exc: raise ValueError('There are too few labeled rows in a class for an 80/20 stratified split. Add observations or revise the problem.') from exc
        train=[int(i) for i in train];test=[int(i) for i in test]
    else: raise ValueError('Choose Random or Date for the split.')
    if problem['task']=='Classification' and frame.iloc[train][target].nunique()<2:
        raise ValueError('The training sample needs more than one outcome class. Revise the date or problem.')
    return {'train':train,'test':test,'strategy':strategy,'date_column':date_column if strategy=='Date' else None,'dropped_target':int(len(frame)-len(eligible)),'random_state':random_state}


def leakage_findings(training,problem,features):
    """No fitted estimator; suspicious associations are flags, not performance estimates."""
    target=problem.get('target');flags=[]
    if target is None: return flags
    y=training[target]
    for c in features:
        if c==target or c not in training: continue
        x=training[c];valid=x.notna() & y.notna();x=x[valid];z=y[valid]
        if len(x)<10 or x.nunique()<2: continue
        score=None;kind=None
        if problem['task']=='Regression' and pd.api.types.is_numeric_dtype(x):
            r=x.astype(float).corr(z.astype(float))
            if pd.notna(r) and abs(r)>.95:score=float(abs(r));kind='absolute correlation'
        elif problem['task']=='Classification' and z.nunique()==2 and pd.api.types.is_numeric_dtype(x):
            positive=problem.get('event_value',z.iloc[0]);binary=(z==positive).astype(int)
            if binary.nunique()==2:
                auc=float(roc_auc_score(binary,x.astype(float)))
                if max(auc,1-auc)>.95:score=max(auc,1-auc);kind='single-input AUC (either direction)'
        elif problem['task']=='Classification' and x.nunique()<=20:
            table=pd.crosstab(x.astype(str),z.astype(str))
            if len(table)>1 and table.sum(axis=1).min()>=5:
                purity=float(table.max(axis=1).sum()/table.to_numpy().sum())
                baseline=float(z.value_counts(normalize=True).max())
                if purity>.95 and purity>baseline+.05:score=purity;kind='within-group outcome purity'
        if score is not None:
            flags.append({'column':c,'measure':kind,'value':score,'rows':len(x),'reason':'This training-only association is unusually strong. Would you know this value at decision time? It may also be a legitimate predictor; confirm its timing.'})
    return flags


SENSITIVE={'gender','sex','race','ethnicity','ethnic','religion','religious','marital','marriage','married','political','party','disability','disabled','nationality','citizenship','pregnant','pregnancy'}
THINGS={'home','house','building','property','account','loan','car','vehicle','card','asset','company','firm','business','policy','contract'}


def name_words(column):
    """Split snake_case, spaces and CamelCase: MaritalStatus -> marital, status."""
    return {w.casefold() for w in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+|[^\W\d_a-zA-Z]+',str(column))}


def is_sensitive(words):
    # Age describes a person unless the name says whose age it is, such as home_age.
    return bool(words & SENSITIVE) or ('age' in words and not words & THINGS)


def preparation_recommendations(wf):
    frame=wf.analysis_df;roles=dict(zip(wf.column_types.Column,wf.column_types['Use as']))
    target=(wf.problem or {}).get('target');leakage=(wf.problem or {}).get('leakage',[])
    flags={v['column']:v for v in wf.prepare_findings} if wf.split_indices is not None else {}
    result=[]
    for c in frame:
        words=name_words(c)
        sensitive=is_sensitive(words)
        post=bool(words & {'after','post','chargeoff','paid','duration'})
        use=True;reason='No problem found.'
        if c==target:use=False;reason='This is the outcome to predict, not an input.'
        elif roles.get(c) in ('Identifier','Ignore'):use=False;reason='Reference code or ignored field; leave it out to avoid memorizing records.'
        elif sensitive:use=False;reason='Sensitive attribute: off by default. Check fairness and your policy before using it.'
        elif c in leakage or c in flags or post:use=False;reason='Possible leakage: would you already know this value when you decide?'
        elif frame[c].nunique()<=1:use=False;reason='No variation in the current analysis sample.'
        elif roles.get(c)=='Date':use=False;reason='Use this for a time split if appropriate; exclude as an input by default.'
        elif roles.get(c)=='Text' and frame[c].nunique()>100:use=False;reason='Many distinct text values; review whether this is a reference or free text.'
        result.append({'Column':c,'Use':use,'Reason':reason,'Sensitive':sensitive})
    return result


def column_plan(frame,features,schema):
    roles=dict(zip(schema.Column,schema['Use as']))
    rows=[]
    for c in frame:
        if c not in features:action='Leave out of the model inputs'
        elif roles.get(c)=='Number' or pd.api.types.is_datetime64_any_dtype(frame[c]):action='Fill empty values with training median → scale using training values'
        else:action='Fill with most frequent training value → one-hot encode; unseen groups are tolerated'
        if c in features and pd.api.types.is_datetime64_any_dtype(frame[c]):action='Convert dates to seconds from a fixed origin → '+action
        rows.append({'Column':c,'What happens':action})
    return pd.DataFrame(rows)
