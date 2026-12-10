"""The single gateway to held-out test values; model and cutoff must be frozen."""
import hashlib
import json
from datetime import datetime,timezone
import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score,confusion_matrix,precision_score,recall_score,root_mean_squared_error,mean_absolute_error,r2_score,balanced_accuracy_score,accuracy_score,f1_score,roc_curve,precision_recall_curve,average_precision_score


def split_key(wf):
    if wf.split_indices is None:return None
    source=wf.source.get('data',b'') if wf.source else b''
    payload=[hashlib.sha256(source).hexdigest(),wf.split_indices.get('test')]
    return hashlib.sha256(json.dumps(payload,default=str).encode()).hexdigest()


def test_was_used(wf):
    key=split_key(wf)
    return key is not None and key in wf.test_used_keys

# Prevent pytest collecting the imported helper as a test.
test_was_used.__test__=False


def decision_signature(wf):
    record=wf.trained_results.get(wf.chosen_model,{})
    model=record.get('pipeline')
    params=model.named_steps['model'].get_params(deep=False) if model is not None else None
    data=[split_key(wf),wf.chosen_model,record.get('params'),params,wf.selected_features,wf.problem,wf.cutoff,wf.costs]
    return hashlib.sha256(json.dumps(data,sort_keys=True,default=str).encode()).hexdigest()


def binary_metrics(y,p,cutoff):
    predicted=(np.asarray(p)>=cutoff).astype(int)
    matrix=confusion_matrix(y,predicted,labels=[0,1])
    return {'cutoff':float(cutoff),'confusion_matrix':matrix.tolist(),'precision':float(precision_score(y,predicted,zero_division=0)),'recall':float(recall_score(y,predicted,zero_division=0)),'accuracy':float(accuracy_score(y,predicted)),'f1':float(f1_score(y,predicted,zero_division=0))}


def curve_points(y,p,limit=300):
    """ROC and precision-recall curves, thinned for display. Both need cases of each outcome."""
    def thin(a,b):
        keep=np.unique(np.linspace(0,len(a)-1,min(limit,len(a))).astype(int))
        return {'x':np.asarray(a)[keep].tolist(),'y':np.asarray(b)[keep].tolist()}
    fpr,tpr,_=roc_curve(y,p,drop_intermediate=False);precision,recall,_=precision_recall_curve(y,p)
    return {'roc':thin(fpr,tpr),'pr':thin(recall,precision)}


def held_up(cv_mean,test_value,metric):
    if test_value is None:return 'The test sample has no usable score for this metric; no comparison can be made.'
    worse=test_value>cv_mean*1.15 if metric=='RMSE' else test_value<cv_mean-.05
    if worse:return 'The model did worse on new data than during training. Treat its predictions with care.'
    return 'The model did about as well on new data as during training. That is a good sign, not a guarantee.'


def final_test(wf):
    from src.training import training_data
    if wf.test_result is not None:return wf.test_result
    if not wf.is_unlocked('test') or not wf.is_complete('cutoff'):raise ValueError('Fix the model and decision rule before opening Final test.')
    if wf.problem['task']=='Clustering':
        wf.test_result={'skipped':True,'reason':'Clustering has no labeled prediction target or supervised holdout test.'};wf.complete('test');return wf.test_result
    if test_was_used(wf):raise ValueError('This held-out sample has already been used. It cannot be evaluated again.')
    if not wf.decision_lock or wf.decision_lock!=decision_signature(wf):raise ValueError('The chosen model or cutoff changed after confirmation. Confirm the decision rule first.')
    X,y,classes,metric=training_data(wf)
    fitted=clone(wf.trained_results[wf.chosen_model]['pipeline'])
    fitted.fit(X,y)  # Training values only, including all rows excluded from the tuning sample.
    key=split_key(wf)
    wf.test_used_keys.add(key)  # Spend the holdout before reading it; failures cannot silently retry it.
    record=wf.trained_results[wf.chosen_model]
    try:
        test=wf.reviewed_df.iloc[wf.split_indices['test']]
        if len(test)==0:raise ValueError('No test rows were reserved.')
        testX=test[wf.selected_features];actual=test[wf.problem['target']]
        if actual.isna().any():raise ValueError('Test targets are missing; this split cannot be assessed.')
        result={'source':'held_out_test','model':wf.chosen_model,'rows':len(test),'metric':metric,'cv_mean':record['mean'],'cv_se':record['se'],'timestamp_utc':datetime.now(timezone.utc).isoformat()}
        if metric=='ROC AUC':
            testy=actual.eq(wf.problem['event_value']).to_numpy(dtype=int)
            prob=fitted.predict_proba(testX)[:,1]
            auc=float(roc_auc_score(testy,prob)) if len(np.unique(testy))==2 else None
            result.update(auc=auc,chosen_cutoff=binary_metrics(testy,prob,wf.cutoff),reference_cutoff=binary_metrics(testy,prob,.5),score=auc)
            if auc is not None:result.update(curves=curve_points(testy,prob),average_precision=float(average_precision_score(testy,prob)))
            if auc is None:result['notice']='Only one outcome class is present in test; AUC is undefined.'
        elif metric=='RMSE':
            predicted=fitted.predict(testX);testy=actual.to_numpy(dtype=float)
            result.update(rmse=float(root_mean_squared_error(testy,predicted)),mae=float(mean_absolute_error(testy,predicted)),r2=float(r2_score(testy,predicted)) if len(testy)>1 else None)
            keep=np.unique(np.linspace(0,len(testy)-1,min(1000,len(testy))).astype(int))
            result['points']={'actual':testy[keep].tolist(),'predicted':np.asarray(predicted,dtype=float)[keep].tolist()}
            result['score']=result['rmse']
        else:
            mapping={v:i for i,v in enumerate(classes)}
            encoded=actual.map(mapping)
            if encoded.isna().any():
                # Unseen test classes count as errors, rather than being silently dropped.
                testy=np.array([mapping.get(v,-1) for v in actual])
            else:testy=encoded.to_numpy(dtype=int)
            predicted=fitted.predict(testX)
            labels=sorted(set(testy)|set(predicted))
            result.update(balanced_accuracy=float(balanced_accuracy_score(testy,predicted)),accuracy=float(accuracy_score(testy,predicted)),f1=float(f1_score(testy,predicted,labels=labels,average='macro',zero_division=0)),confusion_matrix=confusion_matrix(testy,predicted,labels=labels).tolist(),class_tokens=[f'class_{int(i)+1}' if i>=0 else 'unseen_class' for i in labels])
            result['score']=result['balanced_accuracy']
        result['comparison']=held_up(record['mean'],result['score'],metric)
    except Exception:
        wf.test_result={'source':'held_out_test','model':wf.chosen_model,'failed':True,'notice':'The final check could not be completed. The holdout was opened and will stay locked against repeat testing.'}
        raise ValueError(wf.test_result['notice']) from None
    wf.test_result=result;wf.final_pipeline=fitted;wf.complete('test')
    return result
