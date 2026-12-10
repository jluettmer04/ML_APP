"""Cross-validated model search and interpretation. No held-out test access."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV,StratifiedKFold,KFold,TimeSeriesSplit,train_test_split,ParameterGrid,cross_val_predict
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,make_scorer,precision_score,recall_score,f1_score
from src.models import registry,model_pipeline
from src.state import RANDOM_STATE

TUNING_LIMIT=10000
FOLDS=(3,5,10)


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


def folds_for(wf):
    value=wf.train_settings.get('folds',5)
    return value if value in FOLDS else 5


def cv_for(y,task,ordered=False,folds=5):
    if task=='Classification':
        if min(np.unique(y,return_counts=True)[1])<folds:raise ValueError(f'Cross-validation with {folds} folds needs at least {folds} training rows in every class. Choose fewer folds, add data or revise the problem.')
        return StratifiedKFold(n_splits=folds,shuffle=True,random_state=RANDOM_STATE)
    if len(y)<folds:raise ValueError(f'Cross-validation with {folds} folds needs at least {folds} training rows.')
    # Over time, every check must learn from the past and predict what came later.
    if ordered and len(y)>=6*folds:return TimeSeriesSplit(n_splits=folds)
    return KFold(n_splits=folds,shuffle=True,random_state=RANDOM_STATE)


def over_time(wf):
    return bool(wf.split_indices) and wf.split_indices.get('strategy')=='Date' and wf.problem['task']=='Regression'


# Every model gets all of these in the same checks. The first one is used for tuning.
MEASURES={
    'ROC AUC':{'ROC AUC':'roc_auc','Accuracy':'accuracy','Precision':make_scorer(precision_score,zero_division=0),'Recall':make_scorer(recall_score,zero_division=0),'F1 score':make_scorer(f1_score,zero_division=0),'Log loss':'neg_log_loss'},
    'Balanced accuracy':{'Balanced accuracy':'balanced_accuracy','Accuracy':'accuracy','F1 score':'f1_macro'},
    'RMSE':{'RMSE':'neg_root_mean_squared_error','MAE':'neg_mean_absolute_error','MSE':'neg_mean_squared_error','R²':'r2'},
}
LOWER={'RMSE','MAE','MSE','Log loss'}


def available_measures(wf):
    good=[r for r in wf.trained_results.values() if r['status']=='ok' and 'mean' in r]
    if not good:return []
    return [m for m in MEASURES.get(good[0]['metric'],{}) if m==good[0]['metric'] or all(m in r.get('scores',{}) for r in good)]


def score_of(record,measure=None):
    if measure is None or measure==record['metric']:return record['mean'],record['se']
    value=record['scores'][measure];return value['mean'],value['se']


def chosen_measure(wf):
    options=available_measures(wf);value=wf.train_settings.get('measure')
    return value if value in options else (options[0] if options else None)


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
    sampleX=X.iloc[positions];sampley=y[positions];n_folds=folds_for(wf);folds=cv_for(sampley,task,over_time(wf),n_folds);models=registry(task)
    selected=list(dict.fromkeys(['baseline']+list(keys)))
    if any(key not in models for key in selected):raise ValueError('Choose available models.')
    wf.invalidate_from('train')
    for i,key in enumerate(selected):
        spec=models[key];progress(f'Training {spec.label}',i,len(selected))
        try:
            if len(ParameterGrid(spec.grid))>8:raise ValueError('The model grid exceeds eight candidates.')
            search=GridSearchCV(model_pipeline(wf.preprocessing,spec.estimator),spec.grid,scoring=MEASURES[metric],cv=folds,n_jobs=1,refit=metric,error_score='raise')
            search.fit(sampleX,sampley)
            index=search.best_index_
            found=search.cv_results_
            def folds_of(name,i):return np.array([found[f'split{fold}_test_{name}'][i] for fold in range(n_folds)],dtype=float)
            scores=folds_of(metric,index);others={};steps=[]
            for name in MEASURES[metric]:
                values=folds_of(name,index)*(-1 if name in LOWER else 1)
                if np.isfinite(values).all():others[name]={'mean':float(values.mean()),'se':float(values.std(ddof=1)/np.sqrt(n_folds))}
            for i,params in enumerate(found['params']):
                values=folds_of(metric,i)*(-1 if metric in LOWER else 1)
                steps.append({'params':params,'mean':float(values.mean()),'se':float(values.std(ddof=1)/np.sqrt(n_folds)),'best':i==index})
            if not np.isfinite(scores).all():raise ValueError('Cross-validation returned an undefined score.')
            mean=float(scores.mean());se=float(scores.std(ddof=1)/np.sqrt(n_folds))
            wf.trained_results[key]={'status':'ok','label':spec.label,'metric':metric,'mean':-mean if metric=='RMSE' else mean,'se':se,'fold_scores':(-scores if metric=='RMSE' else scores).tolist(),'params':search.best_params_,'scores':others,'folds':n_folds,'tuning':steps,'simplicity':spec.simplicity,'pipeline':search.best_estimator_,'tuning_rows':len(sampleX),'training_rows':len(X),'classes':classes,'combinations':len(ParameterGrid(spec.grid))}
        except Exception as exc:
            wf.trained_results[key]={'status':'failed','label':spec.label,'reason':'This model could not complete cross-validation. Check class counts, input types or model suitability.','error_type':type(exc).__name__}
        progress(f'Finished {spec.label}',i+1,len(selected))
    if any(r['status']=='ok' for r in wf.trained_results.values()):wf.complete('train')
    return wf.trained_results


def leaderboard(wf):
    return pd.DataFrame([{'Key':key,'Model':r['label'],'Status':r['status'],'CV mean':r.get('mean'),'Standard error':r.get('se'),'Metric':r.get('metric'),'Tuning rows':r.get('tuning_rows')} for key,r in wf.trained_results.items()])


def recommend(wf,measure=None):
    good={k:r for k,r in wf.trained_results.items() if r['status']=='ok'}
    if not good:raise ValueError('Train at least one model successfully.')
    if wf.problem['task']=='Clustering':return max(good,key=lambda k:good[k]['silhouette'])
    measure=measure or chosen_measure(wf) or next(iter(good.values()))['metric'];lower=measure in LOWER
    scored={k:score_of(r,measure) for k,r in good.items()}
    best=min(scored,key=lambda k:scored[k][0]) if lower else max(scored,key=lambda k:scored[k][0])
    value,margin=scored[best]
    eligible=[k for k,s in scored.items() if s[0]<=value+margin+1e-12] if lower else [k for k,s in scored.items() if s[0]>=value-margin-1e-12]
    return min(eligible,key=lambda k:(good[k]['simplicity'],scored[k][0] if lower else -scored[k][0]))


def too_good(wf,key):
    """A near-perfect validation score usually means that an input already contains the answer."""
    record=wf.trained_results.get(key,{});base=wf.trained_results.get('baseline',{})
    if key=='baseline' or record.get('status')!='ok' or 'mean' not in record:return False
    if record['metric']=='RMSE':return base.get('status')=='ok' and base['mean']>0 and record['mean']<=.15*base['mean']
    return record['mean']>=.99


def scoreboard(wf,best=None,measure=None):
    """Successful models, best first, in words a reader understands."""
    good=[(k,r) for k,r in wf.trained_results.items() if r['status']=='ok' and 'mean' in r]
    if not good:return pd.DataFrame()
    measure=measure or good[0][1]['metric'];lower=measure in LOWER;name='Typical error (RMSE)' if measure=='RMSE' else measure
    good.sort(key=lambda item:score_of(item[1],measure)[0]*(1 if lower else -1))
    return pd.DataFrame([{'Model':('★ ' if k==best else '')+r['label'],name:score_of(r,measure)[0],'Uncertainty (±)':score_of(r,measure)[1]} for k,r in good])


def measures_table(wf,best=None,measure=None):
    """One row per model with every measure, best first."""
    order=scoreboard(wf,best,measure).get('Model',[]);options=available_measures(wf)
    rows={('★ ' if k==best else '')+r['label']:{m:score_of(r,m)[0] for m in options} for k,r in wf.trained_results.items() if r['status']=='ok' and 'mean' in r}
    return pd.DataFrame([{'Model':m,**rows[m]} for m in order])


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
        probabilities=cross_val_predict(clone(record['pipeline']),X,y,cv=cv_for(y,'Classification',folds=record.get('folds',5)),method='predict_proba',n_jobs=1)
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
