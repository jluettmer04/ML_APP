"""Five-fold model search and interpretation. No held-out test access."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV,StratifiedKFold,KFold,TimeSeriesSplit,train_test_split,ParameterGrid,cross_val_predict
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.models import registry,model_pipeline
from src.state import RANDOM_STATE

TUNING_LIMIT=10000


def training_data(wf):
    if not wf.is_complete('prepare') or wf.split_indices is None:raise ValueError('Confirm Prepare before training.')
    frame=wf.analysis_df
    X=frame[wf.selected_features]
    if wf.problem['task']=='Clustering':return X,None,[],None
    target=frame[wf.problem['target']]
    if target.isna().any():raise ValueError('Training targets must be populated.')
    if wf.problem['task']=='Regression':return X,target.to_numpy(dtype=float),[], 'RMSE'
    if target.nunique()==2:
        event=wf.problem.get('event_value')
        if not target.eq(event).any():raise ValueError('The chosen event is absent from training. Review the problem.')
        return X,target.eq(event).to_numpy(dtype=int),[], 'ROC AUC'
    y,classes=pd.factorize(target,sort=False)
    return X,y,classes.tolist(),'Balanced accuracy'


def cv_for(y,task,ordered=False):
    if task=='Classification':
        if min(np.unique(y,return_counts=True)[1])<5:raise ValueError('Five-fold classification needs at least five training rows in every class. Add data or revise the problem.')
        return StratifiedKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)
    if len(y)<5:raise ValueError('Five-fold validation needs at least five training rows.')
    # Over time, every check must learn from the past and predict what came later.
    if ordered and len(y)>=30:return TimeSeriesSplit(n_splits=5)
    return KFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)


def over_time(wf):
    return bool(wf.split_indices) and wf.split_indices.get('strategy')=='Date' and wf.problem['task']=='Regression'


def scoring_for(metric):
    return {'ROC AUC':'roc_auc','Balanced accuracy':'balanced_accuracy','RMSE':'neg_root_mean_squared_error'}[metric]


def tuning_positions(y,task):
    indices=np.arange(len(y))
    if len(y)<=TUNING_LIMIT:return indices
    try:
        sample,_=train_test_split(indices,train_size=TUNING_LIMIT,random_state=RANDOM_STATE,stratify=y if task=='Classification' else None)
    except ValueError as exc:raise ValueError('The tuning sample cannot preserve the outcome classes.') from exc
    return sample


def train_models(wf,keys,progress=lambda *args:None):
    from src.evaluation import test_was_used
    if not wf.is_unlocked('train'):raise ValueError('Complete Prepare first.')
    if test_was_used(wf):raise ValueError('Final test has already been revealed for this split. Models are locked.')
    if wf.problem['task']=='Clustering':return train_clusters(wf,progress)
    X,y,classes,metric=training_data(wf);task=wf.problem['task'];positions=np.sort(tuning_positions(y,task)) if over_time(wf) else tuning_positions(y,task)
    sampleX=X.iloc[positions];sampley=y[positions];folds=cv_for(sampley,task,over_time(wf));models=registry(task)
    selected=list(dict.fromkeys(['baseline']+list(keys)))
    if any(key not in models for key in selected):raise ValueError('Choose available models.')
    wf.invalidate_from('train')
    for i,key in enumerate(selected):
        spec=models[key];progress(f'Training {spec.label}',i,len(selected))
        try:
            if len(ParameterGrid(spec.grid))>8:raise ValueError('The model grid exceeds eight candidates.')
            search=GridSearchCV(model_pipeline(wf.preprocessing,spec.estimator),spec.grid,scoring=scoring_for(metric),cv=folds,n_jobs=1,refit=True,error_score='raise')
            search.fit(sampleX,sampley)
            index=search.best_index_
            scores=np.array([search.cv_results_[f'split{fold}_test_score'][index] for fold in range(5)],dtype=float)
            if not np.isfinite(scores).all():raise ValueError('Cross-validation returned an undefined score.')
            mean=float(scores.mean());se=float(scores.std(ddof=1)/np.sqrt(5))
            wf.trained_results[key]={'status':'ok','label':spec.label,'metric':metric,'mean':-mean if metric=='RMSE' else mean,'se':se,'fold_scores':(-scores if metric=='RMSE' else scores).tolist(),'params':search.best_params_,'simplicity':spec.simplicity,'pipeline':search.best_estimator_,'tuning_rows':len(sampleX),'training_rows':len(X),'classes':classes,'combinations':len(ParameterGrid(spec.grid))}
        except Exception as exc:
            wf.trained_results[key]={'status':'failed','label':spec.label,'reason':'This model could not complete five-fold validation. Check class counts, input types or model suitability.','error_type':type(exc).__name__}
        progress(f'Finished {spec.label}',i+1,len(selected))
    if any(r['status']=='ok' for r in wf.trained_results.values()):wf.complete('train')
    return wf.trained_results


def leaderboard(wf):
    return pd.DataFrame([{'Key':key,'Model':r['label'],'Status':r['status'],'CV mean':r.get('mean'),'Standard error':r.get('se'),'Metric':r.get('metric'),'Tuning rows':r.get('tuning_rows')} for key,r in wf.trained_results.items()])


def recommend(wf):
    good={k:r for k,r in wf.trained_results.items() if r['status']=='ok'}
    if not good:raise ValueError('Train at least one model successfully.')
    if wf.problem['task']=='Clustering':return max(good,key=lambda k:good[k]['silhouette'])
    lower=next(iter(good.values()))['metric']=='RMSE'
    best=min(good,key=lambda k:good[k]['mean']) if lower else max(good,key=lambda k:good[k]['mean'])
    value=good[best]['mean'];margin=good[best]['se']
    eligible=[k for k,r in good.items() if r['mean']<=value+margin+1e-12] if lower else [k for k,r in good.items() if r['mean']>=value-margin-1e-12]
    return min(eligible,key=lambda k:(good[k]['simplicity'],good[k]['mean'] if lower else -good[k]['mean']))


def too_good(wf,key):
    """A near-perfect validation score usually means that an input already contains the answer."""
    record=wf.trained_results.get(key,{});base=wf.trained_results.get('baseline',{})
    if key=='baseline' or record.get('status')!='ok' or 'mean' not in record:return False
    if record['metric']=='RMSE':return base.get('status')=='ok' and base['mean']>0 and record['mean']<=.15*base['mean']
    return record['mean']>=.99


def scoreboard(wf,best=None):
    """Successful models, best first, in words a reader understands."""
    good=[(k,r) for k,r in wf.trained_results.items() if r['status']=='ok' and 'mean' in r]
    if not good:return pd.DataFrame()
    lower=good[0][1]['metric']=='RMSE';name='Typical error (RMSE)' if lower else good[0][1]['metric']
    good.sort(key=lambda item:item[1]['mean'] if lower else -item[1]['mean'])
    return pd.DataFrame([{'Model':('★ ' if k==best else '')+r['label'],name:r['mean'],'Uncertainty (±)':r['se']} for k,r in good])


def importance(wf,key):
    record=wf.trained_results[key]
    if 'importance' in record:return record['importance']
    X,y,_,metric=training_data(wf)
    positions=np.random.default_rng(RANDOM_STATE).choice(len(X),min(len(X),2000),replace=False)
    result=permutation_importance(record['pipeline'],X.iloc[positions],y[positions],scoring=scoring_for(metric),n_repeats=3,random_state=RANDOM_STATE,n_jobs=1)
    rows=[{'Column':c,'Importance':float(v),'Variation':float(e)} for c,v,e in zip(X.columns,result.importances_mean,result.importances_std)]
    rows.sort(key=lambda r:r['Importance'],reverse=True)
    record['importance']=rows[:10]
    return record['importance']


def choose_model(wf,key):
    from src.evaluation import test_was_used
    if not wf.is_unlocked('compare') or key not in wf.trained_results or wf.trained_results[key]['status']!='ok':raise ValueError('Choose a successfully trained model.')
    if test_was_used(wf):raise ValueError('The model is locked after Final test.')
    if wf.chosen_model!=key:
        wf.invalidate_from('compare');wf.chosen_model=key
    wf.complete('compare')


def oof_probabilities(wf):
    if wf.chosen_model is None:raise ValueError('Choose a model first.')
    record=wf.trained_results[wf.chosen_model]
    if 'oof_probability' not in record:
        X,y,_,metric=training_data(wf)
        if metric!='ROC AUC':raise ValueError('A binary outcome is needed for a cutoff.')
        probabilities=cross_val_predict(clone(record['pipeline']),X,y,cv=cv_for(y,'Classification'),method='predict_proba',n_jobs=1)
        record['oof_probability']=probabilities[:,1]
        record['oof_y']=y
    return record['oof_y'],record['oof_probability']


def train_clusters(wf,progress=lambda *args:None):
    X,_,_,_=training_data(wf)
    if len(X)<3:raise ValueError('Clustering needs at least three observations.')
    wf.invalidate_from('train')
    for k in range(2,9):
        progress(f'Grouping records with k = {k}',k-2,7)
        if k>=len(X):
            wf.trained_results[f'kmeans_{k}']={'status':'failed','label':f'{k} groups','reason':'There are too few rows for this number of groups.'};continue
        try:
            pipeline=model_pipeline(wf.preprocessing,KMeans(n_clusters=k,n_init=10,random_state=RANDOM_STATE))
            labels=pipeline.fit_predict(X)
            matrix=pipeline.named_steps['preprocess'].transform(X)
            silhouette=float(silhouette_score(matrix,labels,sample_size=min(2000,len(X)),random_state=RANDOM_STATE))
            wf.trained_results[f'kmeans_{k}']={'status':'ok','label':f'{k} groups','k':k,'inertia':float(pipeline.named_steps['model'].inertia_),'silhouette':silhouette,'pipeline':pipeline,'labels':labels,'training_rows':len(X)}
        except Exception as exc:
            wf.trained_results[f'kmeans_{k}']={'status':'failed','label':f'{k} groups','reason':'These inputs could not form distinct groups. Review the selected fields.','error_type':type(exc).__name__}
    progress('Grouping complete',7,7)
    if any(r['status']=='ok' for r in wf.trained_results.values()):wf.complete('train')
    return wf.trained_results


def cluster_profiles(wf,key):
    record=wf.trained_results[key];frame=wf.analysis_df[wf.selected_features];labels=record['labels'];rows=[]
    for group in sorted(np.unique(labels)):
        data=frame.iloc[np.flatnonzero(labels==group)]
        row={'Group':int(group)+1,'Rows':len(data)}
        for c in frame:
            if pd.api.types.is_numeric_dtype(data[c]):row[c+' · mean']=float(data[c].mean()) if data[c].notna().any() else None
            else:
                counts=data[c].value_counts();row[c+' · most common']=str(counts.index[0]) if len(counts) else None
        rows.append(row)
    return rows
