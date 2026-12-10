import pandas as pd
import pytest
from src.preprocessing import is_year, make_split, ordered_dates
from src.training import too_good, scoreboard


def yearly(n=40, name='year'): return pd.DataFrame({name: [1960 + i // 4 for i in range(n)], 'quarter': [i % 4 + 1 for i in range(n)], 'y': range(n)})


def test_sorted_years_are_recognized_as_time():
    f = yearly(); assert is_year(f, 'year') and not is_year(f, 'quarter') and not is_year(f, 'y')
    assert not is_year(f.sample(frac=1, random_state=1), 'year')
    assert not is_year(yearly(name='amount'), 'amount') and is_year(yearly(name='FiscalYear'), 'FiscalYear')
    assert not is_year(pd.DataFrame({'years_employed': [1, 2, 3, 4, 5]}), 'years_employed')
    schema = pd.DataFrame({'Column': list(f), 'Use as': ['Number'] * 3}); assert ordered_dates(f, schema) == ['year']


@pytest.mark.parametrize('descending', [False, True])
def test_year_split_tests_on_the_latest_records(descending):
    f = yearly().iloc[::-1 if descending else 1].reset_index(drop=True)
    s = make_split(f, {'task': 'Regression', 'target': 'y'}, 'Date', 'year', 42)
    assert f.iloc[s['train']].year.max() < f.iloc[s['test']].year.min() and len(s['train']) + len(s['test']) == len(f)
    with pytest.raises(ValueError): make_split(f, {'task': 'Regression', 'target': 'y'}, 'Date', 'quarter', 42)


def test_too_good_results_are_flagged():
    from test_model_workflow import prepared
    wf = prepared(); ok = {'status': 'ok', 'se': .01, 'label': 'x'}
    wf.trained_results = {'baseline': {**ok, 'metric': 'RMSE', 'mean': 100.}, 'linear': {**ok, 'metric': 'RMSE', 'mean': 5.}, 'cart': {**ok, 'metric': 'RMSE', 'mean': 40.}}
    assert too_good(wf, 'linear') and not too_good(wf, 'cart') and not too_good(wf, 'baseline')
    assert scoreboard(wf, 'cart').iloc[0, 1] == 5. and scoreboard(wf, 'cart').Model.tolist()[1].startswith('★')
    wf.trained_results = {'logistic': {**ok, 'metric': 'ROC AUC', 'mean': .995}}; assert too_good(wf, 'logistic')


def test_suggestions_stay_after_asking():
    from test_agent import state
    from src.agent import data_key
    from src.agent_ui import suggestions
    wf = state(); first = suggestions(wf, 'explore'); assert len(first) == 3
    for q in first: wf.chat_history.append({'step': 'explore', 'data': data_key(wf), 'question': q, 'answer': {'notice': 'x'}})
    later = suggestions(wf, 'explore'); assert len(later) == 3 and later[0] not in first


def test_models_over_time_never_learn_from_the_future():
    import numpy as np
    from src.training import cv_for
    for train, test in cv_for(np.arange(60.), 'Regression', True).split(np.zeros((60, 1))): assert train.max() < test.min()
    assert cv_for(np.arange(10.), 'Regression', True).shuffle and cv_for(np.array([0, 1] * 20), 'Classification', True).shuffle
