import pandas as pd
import pytest
from src.state import WorkflowState
from src.workflow import STEPS


def test_only_upload_unlocked_at_start_and_no_skip_with_partial_flags():
    wf = WorkflowState()
    assert wf.is_unlocked('upload')
    assert all(not wf.is_unlocked(s.key) for s in STEPS[1:])
    wf.completed = ['inspect', 'explore']
    assert not wf.is_unlocked('define')


@pytest.mark.parametrize('step', [s.key for s in STEPS])
def test_upstream_invalidation_clears_all_later_artifacts(step):
    wf = WorkflowState(completed=[s.key for s in STEPS], raw_df='raw', column_types='types',
                       problem='old question', split_indices='split', trained_results={'x': 1},
                       chosen_model='model', test_result='result', cutoff=.3, costs='costs',
                       final_pipeline='fitted', predictions='scores', report='report')
    wf.invalidate_from(step)
    i = next(i for i,s in enumerate(STEPS) if s.key == step)
    assert wf.completed == [s.key for s in STEPS[:i]]
    assert wf.report is None
    if i <= 9: assert wf.predictions is None and wf.final_pipeline is None
    if i <= 5: assert wf.trained_results == {} and wf.test_result is None
    if i > 0: assert wf.raw_df == 'raw'


def test_confirmation_is_explicit_and_copies_data():
    wf = WorkflowState(); wf.set_source('original.csv', b'a\n1')
    assert not wf.is_complete('upload')
    frame = pd.DataFrame({'a': [1, 2, 3]}); schema = pd.DataFrame({'Column': ['a'], 'Use as': ['Number']})
    wf.confirm_upload(frame, schema, 'signature', '.')
    frame.iloc[0,0] = 999
    assert wf.raw_df.iloc[0,0] == 1
    assert wf.is_unlocked('inspect') and not wf.is_unlocked('explore')
    wf.set_source('replacement.csv', b'b\n2')
    assert wf.completed == [] and wf.raw_df is None


def test_noop_settings_and_types_do_not_clear_work_but_real_changes_do():
    from src.dataio import ReadOptions, schema_for
    wf = WorkflowState(); wf.set_source('a.csv', b'a\n1\n2\n3')
    frame = pd.DataFrame({'a': ['1', '2', '3']}); schema = schema_for(frame)
    wf.confirm_upload(frame, schema, 'signature', 'Auto')
    assert not wf.update_upload_options(decimal='Auto')
    assert not wf.update_upload_schema(schema.copy())
    assert wf.is_complete('upload') and wf.analysis_df is wf.typed_df
    wf.trained_results = {'old_model': 'fitted'}
    assert wf.update_upload_options(decimal='.')
    assert wf.upload_options.decimal == '.'
    assert wf.typed_df is None and wf.trained_results == {} and not wf.is_complete('upload')
