"""The number of cross-validation folds is the user's choice, and one-setting models show an elbow curve."""
import numpy as np
import pytest
from src.model_pages import elbow_chart
from src.models import registry
from src.training import FOLDS, choose_model, cv_for, folds_for, oof_probabilities, train_models
from test_agent import APP
from test_model_workflow import prepared


@pytest.mark.parametrize('folds', FOLDS)
@pytest.mark.parametrize('task', ['Classification', 'Regression'])
def test_every_fold_choice_trains_and_is_remembered(task, folds):
    wf = prepared(task); wf.train_settings['folds'] = folds; key = 'logistic' if task == 'Classification' else 'linear'; train_models(wf, [key]); r = wf.trained_results[key]
    assert r['status'] == 'ok' and r['folds'] == folds == len(r['fold_scores']) and r['se'] == pytest.approx(np.std(r['fold_scores'], ddof=1) / np.sqrt(folds))
    if task == 'Classification':
        choose_model(wf, key); assert len(oof_probabilities(wf)[0]) == len(wf.split_indices['train'])


def test_five_is_the_default_and_odd_values_are_ignored():
    wf = prepared(); assert folds_for(wf) == 5; wf.train_settings['folds'] = 99; assert folds_for(wf) == 5
    with pytest.raises(ValueError, match='10 folds'): cv_for(np.array([0] * 30 + [1] * 8), 'Classification', folds=10)
    assert cv_for(np.arange(80.), 'Regression', True, 10).get_n_splits() == 10 and cv_for(np.arange(50.), 'Regression', True, 10).shuffle


@pytest.mark.parametrize('task', ['Classification', 'Regression'])
def test_elbow_curve_for_models_with_one_setting(task):
    wf = prepared(task); train_models(wf, [k for k in registry(task) if k != 'baseline'])
    shown = {k for k, r in wf.trained_results.items() if elbow_chart(r) is not None}
    assert shown == ({'logistic', 'cart', 'knn'} if task == 'Classification' else {'ridge', 'lasso', 'cart', 'knn'})


def test_the_fold_choice_works_on_the_page():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=90).run(); at.session_state.wf = prepared(); at.switch_page('app_pages/06_train.py').run()
    assert not at.exception and at.selectbox(key='train_folds').value == 5
    at.selectbox(key='train_folds').select(3).run(); assert not at.exception and any('3-fold' in c.value for c in at.caption)
    next(b for b in at.button if b.label == 'Train selected models').click().run(); assert not at.exception and at.session_state.wf.trained_results['knn']['folds'] == 3
    at.switch_page('app_pages/07_compare.py').run(); assert not at.exception
    at.selectbox(key='compare_model_key').select('knn').run(); assert not at.exception


@pytest.mark.parametrize('task,words', [('Classification', 'For Log loss, lower is better'), ('Regression', 'For RMSE, MAE and MSE, lower is better')])
def test_scores_appear_once_on_compare_and_only_for_this_kind_of_question(task, words):
    from streamlit.testing.v1 import AppTest
    wf = prepared(task); train_models(wf, ['cart'])
    at = AppTest.from_file(APP, default_timeout=90).run(); at.session_state.wf = wf; at.switch_page('app_pages/06_train.py').run()
    assert not at.exception and [list(d.value) for d in at.dataframe] == [['Model', 'Settings tried', 'Best setting']] and any('Done.' in s.value for s in at.success)
    at.switch_page('app_pages/07_compare.py').run(); shown = ' '.join(m.value for m in at.markdown)
    assert not at.exception and words in shown and ('RMSE' in shown) == (task == 'Regression')


def test_group_counts_appear_once_on_compare():
    from streamlit.testing.v1 import AppTest
    wf = prepared('Clustering', n=40); train_models(wf, [])
    at = AppTest.from_file(APP, default_timeout=90).run(); at.session_state.wf = wf; at.switch_page('app_pages/06_train.py').run()
    assert not at.exception and any('7 different numbers of groups' in s.value for s in at.success) and not at.get('plotly_chart')
    at.switch_page('app_pages/07_compare.py').run(); assert not at.exception and at.get('plotly_chart')
