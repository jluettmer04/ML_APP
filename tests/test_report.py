import pytest
from src.report import facts, headline, sections, to_html, business_impact
from src.scoring import prepare_final_model
from test_scoring import finished, CASES


@pytest.mark.parametrize('task,multi', CASES)
def test_report_for_every_kind_of_problem(task, multi):
    wf = finished(task, multi); prepare_final_model(wf); wf.problem_goal = 'Goal <script>alert(1)</script>'; f = facts(wf); page = to_html(f)
    assert headline(f) and sections(f) and '<script>' not in page and 'http' not in page


def test_business_numbers_match_the_test_result():
    wf = finished(); i = business_impact(wf); (tn, fp), (fn, tp) = wf.test_result['chosen_cutoff']['confusion_matrix']
    assert i['chosen'] == {'caught': tp, 'missed': fn, 'alarms': fp, 'cost': 5 * fn + fp} and i['events'] == tp + fn


def test_final_pages_open(monkeypatch):
    from test_agent import app
    monkeypatch.setattr('src.agent.configured_client', lambda: (None, 'offline'))
    for task, multi in CASES:
        wf = finished(task, multi); at = app(wf)
        at.switch_page('app_pages/10_predict.py').run(); assert not at.exception, at.exception
        next(b for b in at.button if b.label == 'Predict').click().run(); assert not at.exception, at.exception
        next(b for b in at.button if b.label == 'Load an example from your data').click().run(); assert not at.exception, at.exception
        wf = at.session_state.wf; wf.complete('predict')
        at.switch_page('app_pages/11_report.py').run(); assert not at.exception, at.exception


def test_final_test_page_shows_every_kind_of_result(monkeypatch):
    from test_agent import app
    monkeypatch.setattr('src.agent.configured_client', lambda: (None, 'offline'))
    for task, multi in CASES:
        at = app(finished(task, multi)); at.switch_page('app_pages/09_decide.py').run(); assert not at.exception, at.exception
        shown = {m.label for m in at.metric}
        if task == 'Classification': assert 'Accuracy' in shown and any(x.startswith('F1') for x in shown)
