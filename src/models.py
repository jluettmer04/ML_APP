"""Small reproducible model registry; every search has at most eight candidates."""
from dataclasses import dataclass
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from src.state import RANDOM_STATE

@dataclass(frozen=True)
class ModelSpec:
    label: str
    estimator: object
    grid: dict
    simplicity: int


def registry(task):
    if task=='Classification':
        return {
            'baseline':ModelSpec('Simple baseline',DummyClassifier(strategy='prior'),{},0),
            'logistic':ModelSpec('Logistic regression',LogisticRegression(max_iter=2000),{'model__C':[.1,1.,10.]},1),
            'cart':ModelSpec('Pruned CART',DecisionTreeClassifier(random_state=RANDOM_STATE),{'model__ccp_alpha':[0.,.001,.01,.03],'model__min_samples_leaf':[1,5]},2),
            'forest':ModelSpec('Random forest',RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=RANDOM_STATE),{'model__max_depth':[5,None],'model__min_samples_leaf':[1,5]},3),
            'boosting':ModelSpec('Gradient boosting',GradientBoostingClassifier(random_state=RANDOM_STATE),{'model__n_estimators':[50,100],'model__learning_rate':[.05,.1],'model__max_depth':[1,2]},4),
        }
    if task=='Regression':
        return {
            'baseline':ModelSpec('Simple baseline',DummyRegressor(strategy='mean'),{},0),
            'linear':ModelSpec('Linear regression',LinearRegression(),{},1),
            'ridge':ModelSpec('Ridge regression',Ridge(solver='lsqr'),{'model__alpha':[.1,1.,10.,100.]},2),
            'lasso':ModelSpec('Lasso regression',Lasso(max_iter=5000),{'model__alpha':[.001,.01,.1,1.]},3),
            'cart':ModelSpec('Pruned CART',DecisionTreeRegressor(random_state=RANDOM_STATE),{'model__ccp_alpha':[0.,.001,.01,.1],'model__min_samples_leaf':[1,5]},4),
            'forest':ModelSpec('Random forest',RandomForestRegressor(n_estimators=100,n_jobs=1,random_state=RANDOM_STATE),{'model__max_depth':[5,None],'model__min_samples_leaf':[1,5]},5),
        }
    return {}


def model_pipeline(preprocessing,estimator):
    pipeline=clone(preprocessing)
    return Pipeline(list(pipeline.steps)+[('model',clone(estimator))])
