"""Data-dependent regularization stays invariant to target units and within CV folds."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid
from src.state import WorkflowState
from src.dataio import schema_for
from src.training import train_models
from src.models import registry


def workflow(scale=1):
    rng=np.random.default_rng(75);n=200
    X=rng.normal(size=(n,3))
    y=(5*np.where(X[:,0]>0,1.,-1.)+X[:,1]+rng.normal(size=n)) * scale
    f=pd.DataFrame(X,columns=['first Ω','second ?','third /']);f['value €']=y
    wf=WorkflowState();wf.set_source('generated.csv',f.to_csv(index=False).encode());wf.confirm_upload(f,schema_for(f),'fixture','Auto');wf.complete('inspect');wf.complete('explore');wf.confirm_problem({'task':'Regression','target':'value €','event':None,'leakage':[]});wf.create_split();wf.confirm_preparation(list(f.columns[:-1]));return wf


def test_tree_and_lasso_choice_independent_of_target_units():
    first=workflow();scaled=workflow(100000)
    train_models(first,['cart','lasso']);train_models(scaled,['cart','lasso'])
    for key in ['cart','lasso']:
        a=first.trained_results[key];b=scaled.trained_results[key]
        assert a['status']==b['status']=='ok'
        left=a['pipeline'].named_steps['model'];right=b['pipeline'].named_steps['model']
        X=first.analysis_df[first.selected_features]
        np.testing.assert_allclose(a['pipeline'].predict(X),b['pipeline'].predict(X)/100000,rtol=1e-5,atol=1e-5)
        if key=='cart':
            assert left.get_depth()==right.get_depth() and left.tree_.node_count==right.tree_.node_count
            assert right.ccp_alpha_/100000**2==pytest.approx(left.ccp_alpha_,rel=1e-6,abs=1e-12)
        else:
            np.testing.assert_array_equal(np.abs(left.coef_)>1e-8,np.abs(right.coef_)/100000>1e-8)
            assert right.alpha_/100000==pytest.approx(left.alpha_)
        assert a['params']==b['params']
        assert a['combinations']<=8


@pytest.mark.parametrize('task',['Regression','Classification'])
def test_pruning_path_uses_each_training_fold_only(monkeypatch,task):
    from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier
    tree=DecisionTreeRegressor if task=='Regression' else DecisionTreeClassifier
    original=tree.cost_complexity_pruning_path;seen=[]
    def path(self,X,y,*a,**k):seen.append(len(y));return original(self,X,y,*a,**k)
    monkeypatch.setattr(tree,'cost_complexity_pruning_path',path)
    wf=workflow()
    if task=='Classification':
        wf.typed_df['value €']=pd.Categorical(np.where(wf.typed_df['value €']>0,'yes','no'))
        wf.invalidate_from('define')
        wf.confirm_problem({'task':'Classification','target':'value €','event':'class_1','leakage':[]});wf.create_split();wf.confirm_preparation(wf.typed_df.columns[:-1].tolist())
    train_models(wf,['cart'])
    assert wf.trained_results['cart']['status']=='ok' and seen
    assert max(seen)==len(wf.analysis_df) and min(seen)==len(wf.analysis_df)*4//5
    assert all(n in (len(wf.analysis_df),len(wf.analysis_df)*4//5) for n in seen)
    assert len(ParameterGrid(registry(task)['cart'].grid))<=8
