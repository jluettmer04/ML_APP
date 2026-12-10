"""Small reproducible model registry; every search has at most eight candidates."""
from dataclasses import dataclass
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
import numpy as np
from sklearn.base import clone, BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.pipeline import Pipeline
from src.state import RANDOM_STATE

class _PathTree(BaseEstimator):
    """Choose actual pruning-path candidates inside fit, after fold-local preprocessing."""
    def __init__(self,pruning_quantile=0.,random_state=RANDOM_STATE):
        self.pruning_quantile=pruning_quantile;self.random_state=random_state

    def fit(self,X,y,sample_weight=None):
        if not 0<=self.pruning_quantile<=1:raise ValueError('Choose a pruning quantile between zero and one.')
        options={'random_state':self.random_state}
        tree=self._tree_type(**options)
        path=tree.cost_complexity_pruning_path(X,y,sample_weight=sample_weight)
        self.ccp_alpha_=float(max(0.,np.quantile(path.ccp_alphas,self.pruning_quantile)))
        self.estimator_=self._tree_type(ccp_alpha=self.ccp_alpha_,**options).fit(X,y,sample_weight=sample_weight)
        self.n_features_in_=self.estimator_.n_features_in_
        self.tree_=self.estimator_.tree_
        if hasattr(self.estimator_,'classes_'):self.classes_=self.estimator_.classes_
        return self

    def predict(self,X):
        check_is_fitted(self);return self.estimator_.predict(X)

    def get_depth(self):
        check_is_fitted(self);return self.estimator_.get_depth()

    @property
    def feature_importances_(self):
        check_is_fitted(self);return self.estimator_.feature_importances_


class PathTreeClassifier(ClassifierMixin,_PathTree):
    _tree_type=DecisionTreeClassifier
    def predict_proba(self,X):
        check_is_fitted(self);return self.estimator_.predict_proba(X)


class PathTreeRegressor(RegressorMixin,_PathTree):
    _tree_type=DecisionTreeRegressor


class TargetScaledLasso(RegressorMixin,BaseEstimator):
    """An alpha ratio is tuned; the penalty gets the units of this fold's target."""
    def __init__(self,alpha_ratio=.01,max_iter=5000):
        self.alpha_ratio=alpha_ratio;self.max_iter=max_iter

    def fit(self,X,y,sample_weight=None):
        if self.alpha_ratio<=0:raise ValueError('The alpha ratio must be positive.')
        scale=float(np.std(y))
        self.target_scale_=scale if scale>0 else 1.
        self.alpha_=float(self.alpha_ratio*self.target_scale_)
        self.estimator_=Lasso(alpha=self.alpha_,max_iter=self.max_iter).fit(X,y,sample_weight=sample_weight)
        self.n_features_in_=self.estimator_.n_features_in_
        self.coef_=self.estimator_.coef_;self.intercept_=self.estimator_.intercept_
        return self

    def predict(self,X):
        check_is_fitted(self);return self.estimator_.predict(X)


class NearestClassifier(KNeighborsClassifier):
    """A small training fold simply asks fewer neighbors."""
    def fit(self,X,y):
        self.n_neighbors=min(self.n_neighbors,X.shape[0]);return super().fit(X,y)


class NearestRegressor(KNeighborsRegressor):
    def fit(self,X,y):
        self.n_neighbors=min(self.n_neighbors,X.shape[0]);return super().fit(X,y)


PRUNING_QUANTILES=[0.,.2,.4,.6,.8,.9,.95,1.]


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
            'cart':ModelSpec('Pruned CART',PathTreeClassifier(),{'model__pruning_quantile':PRUNING_QUANTILES},2),
            'knn':ModelSpec('K-nearest neighbors',NearestClassifier(),{'model__n_neighbors':[1,3,5,9,15,25,41,61]},3),
            'forest':ModelSpec('Random forest',RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=RANDOM_STATE),{'model__max_depth':[5,None],'model__min_samples_leaf':[1,5]},4),
            'boosting':ModelSpec('Gradient boosting',GradientBoostingClassifier(random_state=RANDOM_STATE),{'model__n_estimators':[50,100],'model__learning_rate':[.05,.1],'model__max_depth':[1,2]},5),
        }
    if task=='Regression':
        return {
            'baseline':ModelSpec('Simple baseline',DummyRegressor(strategy='mean'),{},0),
            'linear':ModelSpec('Linear regression',LinearRegression(),{},1),
            'ridge':ModelSpec('Ridge regression',Ridge(solver='lsqr'),{'model__alpha':[.1,1.,10.,100.]},2),
            'lasso':ModelSpec('Lasso regression',TargetScaledLasso(),{'model__alpha_ratio':[.001,.01,.1,1.]},3),
            'cart':ModelSpec('Pruned CART',PathTreeRegressor(),{'model__pruning_quantile':PRUNING_QUANTILES},4),
            'knn':ModelSpec('K-nearest neighbors',NearestRegressor(),{'model__n_neighbors':[1,3,5,9,15,25,41,61]},5),
            'forest':ModelSpec('Random forest',RandomForestRegressor(n_estimators=100,n_jobs=1,random_state=RANDOM_STATE),{'model__max_depth':[5,None],'model__min_samples_leaf':[1,5]},6),
        }
    return {}


def model_pipeline(preprocessing,estimator):
    pipeline=clone(preprocessing)
    return Pipeline(list(pipeline.steps)+[('model',clone(estimator))])
