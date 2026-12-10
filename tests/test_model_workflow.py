"""ML correctness: training isolation, fixed decisions, exact costs, CV and holdout use."""
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid
from src.state import WorkflowState
from src.dataio import schema_for
from src.workflow import STEPS
from src.models import registry,ModelSpec
from src.training import train_models,choose_model,recommend,importance,oof_probabilities,tuning_positions,cv_for
from src.decision import cost_curve,minimum_cost,cutoff_analysis,confirm_cutoff
from src.evaluation import final_test,test_was_used
from src.results_summary import results_summary,results_json


def prepared(task='Classification',n=100,multi=False):
    rng=np.random.default_rng(24)
    frame=pd.DataFrame({'amount Ω':rng.normal(size=n),'area / ?':rng.choice(['a','b','c'],n)})
    if task=='Regression':frame['future €']=frame['amount Ω']*3+rng.normal(size=n)
    elif task=='Classification':frame['event !']=np.tile(['rare','usual','third'] if multi else ['rare','usual'],n//(3 if multi else 2))
    wf=WorkflowState();wf.set_source('generated.csv',frame.to_csv(index=False).encode());wf.confirm_upload(frame,schema_for(frame),'generated','Auto');wf.complete('inspect');wf.complete('explore')
    wf.confirm_problem({'task':task,'target':None if task=='Clustering' else ('future €' if task=='Regression' else 'event !'),'event':'class_1' if task=='Classification' and not multi else None,'leakage':[]})
    wf.create_split();wf.confirm_preparation(['amount Ω','area / ?']);return wf


def test_cutoff_precedes_test_and_gates_it():
    keys=[s.key for s in STEPS];assert keys.index('cutoff')<keys.index('test')
    wf=prepared();train_models(wf,['logistic']);choose_model(wf,'logistic')
    assert not wf.is_unlocked('test')
    with pytest.raises(ValueError):final_test(wf)
    confirm_cutoff(wf,cutoff_analysis(wf));assert wf.is_unlocked('test')


def test_cost_curve_matches_brute_force_and_includes_no_flags():
    y=np.array([1,0,1,0]);p=np.array([.9,.8,.3,.1])
    curve=cost_curve(y,p,5,1)
    for row in curve.to_dict('records'):
        predicted=p>=row['Cutoff'];fp=int(((y==0)&predicted).sum());fn=int(((y==1)&~predicted).sum())
        assert row['Total cost']==fp+5*fn and row['Cost per row']==(fp+5*fn)/4
    best=minimum_cost(curve);assert best['Total cost']==1
    assert minimum_cost(cost_curve([0,0],[1.,1.],5,1))['Total cost']==0
    with pytest.raises(ValueError):cost_curve([0],[.3],-1,1)


def test_grids_bounded_and_sampling_training_only():
    for task in ['Classification','Regression']:
        assert all(len(ParameterGrid(s.grid))<=8 for s in registry(task).values())
    y=np.tile([0,1],6000);positions=tuning_positions(y,'Classification')
    assert len(positions)==10000 and len(set(positions))==10000
    assert y[positions].mean()==.5 and cv_for(y,'Classification').n_splits==5


def test_no_test_values_in_search_importance_or_oof_and_final_single_use(monkeypatch):
    wf=prepared();train_rows=wf.split_indices['train'];test_rows=wf.split_indices['test']
    wf.typed_df.loc[test_rows,'amount Ω']=1e8
    from sklearn.preprocessing import StandardScaler
    original=StandardScaler.fit;means=[]
    def fit(self,X,*args,**kwargs):
        assert np.nanmax(X)<1e8
        means.append(np.nanmean(X,axis=0));return original(self,X,*args,**kwargs)
    monkeypatch.setattr(StandardScaler,'fit',fit)
    train_models(wf,['logistic']);assert wf.trained_results['logistic']['status']=='ok'
    choose_model(wf,'logistic');importance(wf,'logistic');y,p=oof_probabilities(wf)
    assert len(y)==len(p)==len(train_rows) and wf.test_result is None
    analysis=cutoff_analysis(wf);confirm_cutoff(wf,analysis)
    result=final_test(wf);assert result['rows']==len(test_rows) and len(means)>5
    assert final_test(wf) is result
    assert wf.final_pipeline.named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale'].mean_[0]<1e8
    wf.invalidate_from('test')
    with pytest.raises(ValueError,match='already'):final_test(wf)


def test_regression_scores_and_plain_summary():
    wf=prepared('Regression');train_models(wf,list(registry('Regression')));assert all(r['status']=='ok' for r in wf.trained_results.values());choose_model(wf,'ridge');confirm_cutoff(wf)
    result=final_test(wf)
    assert all(np.isfinite(result[k]) for k in ['rmse','mae','r2'])
    parsed=json.loads(results_json(wf));assert parsed['final_test']['source']=='held_out_test'
    assert 'pipeline' not in str(parsed) and 'oof_probability' not in str(parsed)


def test_multiclass_skips_cutoff_and_uses_balanced_accuracy():
    wf=prepared(n=120,multi=True);train_models(wf,['logistic']);choose_model(wf,'logistic');confirm_cutoff(wf)
    assert wf.cutoff is None and wf.cutoff_result['skipped']
    assert np.isfinite(final_test(wf)['balanced_accuracy'])


def test_one_standard_error_recommends_simplest_eligible_model():
    wf=prepared();wf.trained_results={'complex':{'status':'ok','metric':'ROC AUC','mean':.8,'se':.05,'simplicity':4},'simple':{'status':'ok','metric':'ROC AUC','mean':.77,'se':.01,'simplicity':1},'baseline':{'status':'ok','metric':'ROC AUC','mean':.6,'se':.01,'simplicity':0}}
    assert recommend(wf)=='simple'
    wf.problem['task']='Regression'
    for r in wf.trained_results.values():r['metric']='RMSE'
    wf.trained_results['complex'].update(mean=10,se=2);wf.trained_results['simple']['mean']=11;wf.trained_results['baseline']['mean']=20
    assert recommend(wf)=='simple'


def test_failed_model_does_not_stop_other_models(monkeypatch):
    from sklearn.base import BaseEstimator,ClassifierMixin
    class Broken(ClassifierMixin,BaseEstimator):
        def fit(self,X,y):raise ValueError('Deliberate failure')
    import src.training as module
    original=registry('Classification');monkeypatch.setattr(module,'registry',lambda task:{**original,'broken':ModelSpec('Broken',Broken(),{},9)})
    wf=prepared();train_models(wf,['broken','logistic'])
    assert wf.trained_results['broken']['status']=='failed' and wf.trained_results['logistic']['status']=='ok' and wf.is_complete('train')


def test_kmeans_profiles_and_skipped_final_test():
    from src.training import cluster_profiles
    wf=prepared('Clustering',n=40);train_models(wf,[])
    assert sum(r['status']=='ok' for r in wf.trained_results.values())==7
    key=recommend(wf);choose_model(wf,key);assert sum(r['Rows'] for r in cluster_profiles(wf,key))==40
    confirm_cutoff(wf);assert final_test(wf)['skipped']
    assert not test_was_used(wf) and 'clustering_profiles' in results_summary(wf)


def test_decision_tampering_blocks_test():
    wf=prepared();train_models(wf,['logistic']);choose_model(wf,'logistic');confirm_cutoff(wf,cutoff_analysis(wf))
    wf.cutoff=.123
    with pytest.raises(ValueError,match='changed'):final_test(wf)
    assert not test_was_used(wf)


def test_accuracy_f1_and_curves_match_the_test_rows():
    from sklearn.metrics import accuracy_score,f1_score
    from src.evaluation import binary_metrics,curve_points
    y=np.array([0,0,0,1,1]);p=np.array([.1,.6,.2,.9,.4])
    m=binary_metrics(y,p,.5)
    assert m['confusion_matrix']==[[2,1],[1,1]] and m['accuracy']==.6 and m['f1']==.5
    nobody=binary_metrics(y,p,1.1);assert nobody['f1']==0 and nobody['accuracy']==.6
    c=curve_points(np.tile(y,400),np.random.default_rng(0).random(2000))
    assert all(len(v)<=300 for s in c.values() for v in s.values())
    assert (c['roc']['x'][0],c['roc']['y'][0],c['roc']['x'][-1],c['roc']['y'][-1])==(0,0,1,1)


def test_final_test_reports_new_metrics_but_keeps_curves_from_the_agent():
    wf=prepared();train_models(wf,['logistic']);choose_model(wf,'logistic');confirm_cutoff(wf,cutoff_analysis(wf));r=final_test(wf)
    (tn,fp),(fn,tp)=r['chosen_cutoff']['confusion_matrix']
    assert r['chosen_cutoff']['accuracy']==pytest.approx((tn+tp)/r['rows']) and 'curves' in r
    sent=json.loads(results_json(wf))['final_test'];assert 'curves' not in sent and 'f1' in sent['chosen_cutoff']
    wf=prepared(n=120,multi=True);train_models(wf,['logistic']);choose_model(wf,'logistic');confirm_cutoff(wf);r=final_test(wf)
    assert 0<=r['f1']<=1 and 0<=r['accuracy']<=1
