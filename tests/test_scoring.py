"""Predictions: refit on all labeled rows, correct decisions, safe handling of new files."""
import numpy as np
import pandas as pd
import pytest
from src.training import train_models, choose_model
from src.decision import cutoff_analysis, confirm_cutoff
from src.evaluation import final_test
from src.scoring import prepare_final_model, case_frame, score, table, drivers, read_new_cases, template, kind
from test_model_workflow import prepared


def finished(task='Classification', multi=False, model=None):
    wf = prepared(task, n=120, multi=multi)
    key = model or ('logistic' if task == 'Classification' else 'linear')
    train_models(wf, [] if task == 'Clustering' else [key])
    choose_model(wf, 'kmeans_3' if task == 'Clustering' else key)
    confirm_cutoff(wf, cutoff_analysis(wf) if task == 'Classification' and not multi else None)
    final_test(wf); return wf


CASES = [('Classification', False), ('Classification', True), ('Regression', False), ('Clustering', False)]


def test_predictions_are_locked_until_the_final_test():
    wf = prepared(); train_models(wf, ['logistic']); choose_model(wf, 'logistic')
    with pytest.raises(ValueError): prepare_final_model(wf)


def test_final_model_uses_every_labeled_row_once():
    wf = finished(); test_before = dict(wf.test_result); model = prepare_final_model(wf)
    assert model['rows'] == len(wf.split_indices['train']) + len(wf.split_indices['test']) == 120
    scaler = model['pipeline'].named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale']
    assert np.isclose(scaler.mean_[0], wf.reviewed_df['amount Ω'].astype(float).mean())
    assert wf.test_result == test_before and prepare_final_model(wf) is model
    wf.invalidate_from('cutoff'); assert wf.predictions is None


@pytest.mark.parametrize('task,multi', CASES)
def test_single_case_and_file_give_the_same_result(task, multi):
    wf = finished(task, multi); model = prepare_final_model(wf)
    X = case_frame(wf, {'amount Ω': .4, 'area / ?': 'b'}); one = table(wf, model, X)
    raw, typed, notes = read_new_cases(wf, 'new.csv', 'amount Ω,area / ?,extra\n0.4,b,x\n'.encode())
    assert one.iloc[0].tolist() == table(wf, model, typed).iloc[0].tolist() and any('extra' in n for n in notes)
    found = drivers(wf, model, X); assert (found == []) == (task == 'Clustering')


def test_unknown_groups_empty_cells_and_missing_columns():
    wf = finished(); model = prepare_final_model(wf)
    _, X, notes = read_new_cases(wf, 'n.csv', 'amount Ω,area / ?\n1.5,never seen\n,a\n'.encode())
    assert np.isfinite(score(model, X)).all() and any('never seen' in n for n in notes) and any('empty' in n for n in notes)
    with pytest.raises(ValueError, match='missing'): read_new_cases(wf, 'n.csv', 'amount Ω\n1\n2\n'.encode())
    with pytest.raises(ValueError, match='could not be read'): read_new_cases(wf, 'n.csv', 'amount Ω,area / ?\nhello,a\n2,b\n'.encode())
    assert np.isfinite(score(model, case_frame(wf, {}))).all()


def test_decision_follows_the_chosen_cutoff_exactly():
    wf = finished(); model = prepare_final_model(wf); X = wf.reviewed_df[wf.selected_features]
    wf.cutoff = float(np.median(score(model, X))); result = table(wf, model, X)
    assert ((result['Decision'] == 'Flag for review') == (result['Probability'] >= wf.cutoff)).all()


def test_template_round_trip_and_driver_direction():
    wf = finished('Regression'); model = prepare_final_model(wf)
    read_new_cases(wf, 't.csv', template(wf, model))
    high = drivers(wf, model, case_frame(wf, {'amount Ω': 3., 'area / ?': model['typical']['area / ?']}))
    assert high[0]['column'] == 'amount Ω' and high[0]['effect'] > 0 and model['interval'][0] < 0 < model['interval'][1]
