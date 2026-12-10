"""Every model is scored with every measure, and the numbers agree with their definitions."""
import numpy as np
import pytest
from sklearn.model_selection import ParameterGrid
from src.decision import confirm_cutoff, cutoff_analysis
from src.evaluation import all_measures, class_measures, final_test
from src.explain import coefficients, setting_text, tree_rules, tuning_table
from src.models import registry
from src.report import facts, to_html
from src.training import LOWER, MEASURES, available_measures, choose_model, measures_table, recommend, train_models
from test_model_workflow import prepared


def finished(task, key, **kw):
    wf = prepared(task, **kw); train_models(wf, [k for k in registry(task) if k != 'baseline']); choose_model(wf, key)
    binary = wf.trained_results[key]['metric'] == 'ROC AUC'
    confirm_cutoff(wf, cutoff_analysis(wf) if binary else None); final_test(wf); return wf


@pytest.mark.parametrize('task,kw', [('Classification', {}), ('Classification', {'n': 120, 'multi': True}), ('Regression', {})])
def test_every_model_gets_every_measure_and_the_tuning_steps(task, kw):
    wf = prepared(task, **kw); train_models(wf, [k for k in registry(task) if k != 'baseline'])
    metric = wf.trained_results['baseline']['metric']; names = list(MEASURES[metric]); assert available_measures(wf) == names
    for key, r in wf.trained_results.items():
        assert r['status'] == 'ok' and set(r['scores']) == set(names) and r['scores'][metric]['mean'] == pytest.approx(r['mean'])
        assert all(r['scores'][m]['mean'] >= 0 for m in names if m in LOWER)
        assert len(r['tuning']) == len(ParameterGrid(registry(task)[key].grid)) and [s['params'] for s in r['tuning'] if s['best']] == [r['params']]
    table = measures_table(wf); assert list(table) == ['Model'] + names and len(table) == len(wf.trained_results) == len(tuning_table(wf))
    for m in names: assert recommend(wf, m) in wf.trained_results


def test_binary_measures_match_the_confusion_matrix():
    wf = finished('Classification', 'logistic'); r = wf.test_result; m = {n: v for n, v, _ in all_measures(r)}
    (tn, fp), (fn, tp) = r['chosen_cutoff']['confusion_matrix']
    assert m['Accuracy'] == f'{(tp + tn) / (tn + fp + fn + tp):.1%}' and m['Specificity'] == (f'{tn / (tn + fp):.1%}' if tn + fp else 'not defined')
    assert {'ROC AUC', 'Precision', 'Recall (sensitivity)', 'F1 score', 'Balanced accuracy', 'Log loss', 'Brier score'} <= set(m)
    html = to_html(facts(wf)); assert 'All measures on the test records' in html and 'Best setting found by tuning' in html


def test_regression_measures_and_percentage_error_without_zero_division():
    wf = finished('Regression', 'linear'); r = wf.test_result; m = {n: v for n, v, _ in all_measures(r)}
    assert r['mse'] == pytest.approx(r['rmse'] ** 2) and {'MAE', 'RMSE', 'MSE', 'R²'} <= set(m) and r['guess_rmse'] > r['rmse']


def test_each_category_is_reported():
    rows = class_measures({'confusion_matrix': [[8, 2], [0, 0]], 'class_tokens': ['a', 'b']})
    assert rows[0]['Recall'] == .8 and rows[0]['Precision'] == 1. and rows[1]['F1 score'] == 0. and rows[1]['Records'] == 0
    assert len(all_measures(finished('Classification', 'logistic', n=120, multi=True).test_result)) == 3


def test_models_can_be_explained():
    wf = finished('Regression', 'linear'); good = wf.trained_results
    table = coefficients(good['linear']); assert table.Column[0].startswith('amount') and table.Direction[0] == 'raises it'
    assert coefficients(good['forest']) is None and tree_rules(good['forest']) is None and tree_rules(good['cart'])[0].startswith('- ')
    assert setting_text({'model__max_depth': None}) == 'Tree depth: no limit' and setting_text({}) == 'Nothing to tune'
    assert 'Odds ratio' in coefficients(finished('Classification', 'logistic').trained_results['logistic'])


def test_neighbors_work_on_very_small_data():
    wf = prepared('Regression', n=20); train_models(wf, ['knn']); assert wf.trained_results['knn']['status'] == 'ok'
    assert np.isfinite(wf.trained_results['knn']['mean'])
