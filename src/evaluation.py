"""The single gateway to held-out test values; model and cutoff must be frozen."""
import hashlib
import json
from datetime import datetime,timezone
import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score,confusion_matrix,precision_score,recall_score,root_mean_squared_error,mean_absolute_error,r2_score,balanced_accuracy_score,accuracy_score,f1_score,roc_curve,precision_recall_curve,average_precision_score,log_loss,brier_score_loss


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


def all_measures(result):
    """Every test measure as (name, value, what it means), in plain words."""
    def share(v):return 'not defined' if v is None else f'{v:.1%}'
    def plain(v):return 'not defined' if v is None else f'{v:,.0f}' if abs(v)>=1000 else f'{v:,.3f}'
    if result.get('metric')=='ROC AUC':
        m=result['chosen_cutoff'];(tn,fp),(fn,tp)=m['confusion_matrix'];spec=tn/(tn+fp) if tn+fp else None
        rows=[('ROC AUC',plain(result['auc']),'How well cases are ranked. 0.5 is guessing, 1 is perfect.'),
              ('Accuracy',share(m['accuracy']),'Share of all records that were judged correctly.'),
              ('Precision',share(m['precision']),'Of the flagged records, how many were really cases.'),
              ('Recall (sensitivity)',share(m['recall']),'Of all real cases, how many were found.'),
              ('Specificity',share(spec),'Of all other records, how many were rightly left alone.'),
              ('F1 score',plain(m['f1']),'Balance between precision and recall. 1 is perfect.'),
              ('Balanced accuracy',share((m['recall']+spec)/2 if spec is not None else None),'Average of recall and specificity. Fair when one outcome is rare.')]
        if 'average_precision' in result:rows.append(('Average precision',plain(result['average_precision']),'Area under the precision-recall curve.'))
        if 'log_loss' in result:rows+=[('Log loss',plain(result['log_loss']),'How wrong the stated chances are. Lower is better.'),('Brier score',plain(result['brier']),'Squared error of the stated chances. Lower is better.')]
        return rows
    if result.get('metric')=='RMSE':
        rows=[('MAE',plain(result['mae']),'Average size of an error, in the unit of the outcome.'),
              ('RMSE',plain(result['rmse']),'Typical error. Large misses count more.')]
        if 'mse' in result:
            rows.append(('MSE',plain(result['mse']),'Average squared error. RMSE is its square root.'))
            if result.get('mape') is not None:rows.append(('MAPE',share(result['mape']),'Average error as a share of the true value.'))
        rows.append(('R²',plain(result['r2']),'Share of the differences explained. 1 is perfect, 0 is like guessing.'))
        if 'guess_rmse' in result:rows.append(('RMSE of a guess',plain(result['guess_rmse']),'RMSE when always guessing the average. The model should be lower.'))
        return rows
    if result.get('metric')=='Balanced accuracy':
        return [('Balanced accuracy',share(result['balanced_accuracy']),'Average recall over all categories.'),
                ('Accuracy',share(result['accuracy']),'Share of all records that were judged correctly.'),
                ('F1 score (average)',plain(result['f1']),'Average F1 over all categories.')]
    return []


def class_measures(result):
    """Precision, recall and F1 for each category of a multi-class result."""
    matrix=np.array(result['confusion_matrix'],dtype=float);rows=[]
    for i,name in enumerate(result['class_tokens']):
        hit=matrix[i,i];p=hit/matrix[:,i].sum() if matrix[:,i].sum() else 0.;r=hit/matrix[i].sum() if matrix[i].sum() else 0.
        rows.append({'Category':name,'Records':int(matrix[i].sum()),'Precision':p,'Recall':r,'F1 score':2*p*r/(p+r) if p+r else 0.})
    return rows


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
            result.update(log_loss=float(log_loss(testy,prob,labels=[0,1])),brier=float(brier_score_loss(testy,prob)))
            if auc is None:result['notice']='Only one outcome class is present in test; AUC is undefined.'
        elif metric=='RMSE':
            predicted=fitted.predict(testX);testy=actual.to_numpy(dtype=float)
            result.update(rmse=float(root_mean_squared_error(testy,predicted)),mae=float(mean_absolute_error(testy,predicted)),r2=float(r2_score(testy,predicted)) if len(testy)>1 else None)
            guess=np.full(len(testy),float(np.mean(y)))
            result.update(mse=float(np.mean((testy-predicted)**2)),mape=float(np.mean(np.abs((testy-predicted)/testy))) if (np.abs(testy)>1e-9).all() else None,guess_rmse=float(root_mean_squared_error(testy,guess)),guess_mae=float(mean_absolute_error(testy,guess)))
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
