from pathlib import Path
from streamlit.testing.v1 import AppTest
from src.state import WorkflowState
from src.sample import sample_bytes
from src.dataio import read_table, schema_for, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def app():
    return AppTest.from_file(str(ROOT / 'app.py'), default_timeout=20).run()


def test_home_and_sample_require_confirmation():
    at = app()
    assert not at.exception
    next(b for b in at.button if b.label == 'Try with sample data').click().run()
    assert not at.exception
    assert at.title[0].value == 'Upload your data'
    assert at.session_state.wf.completed == []
    assert len(at.dataframe) == 2


def test_upload_confirm_and_unlocked_placeholder():
    at = app()
    wf = at.session_state.wf
    wf.set_source('new_schema.csv', sample_bytes())
    at.switch_page('app_pages/01_upload.py').run()
    assert not at.exception
    assert not next(b for b in at.button if b.label == 'Use this dataset').disabled
    assert not at.checkbox
    next(b for b in at.button if b.label == 'Use this dataset').click().run()
    assert not at.exception
    assert at.session_state.wf.completed == ['upload']
    assert at.title[0].value == 'Inspect'
    assert any('Ready for the next build' in h.value for h in at.subheader)
    assert at.session_state.wf.completed == ['upload']


def test_broken_file_and_locked_direct_route():
    at = app()
    at.session_state.wf.set_source('broken.csv', b'a,b\n1,2\n3')
    at.switch_page('app_pages/01_upload.py').run()
    assert not at.exception
    assert 'Row 3' in at.error[0].value
    at.switch_page('app_pages/06_train.py').run()
    assert not at.exception
    assert any('Complete the previous steps first' in h.value for h in at.subheader)
    assert any(b.label == 'Go to Upload' for b in at.button)


def test_parse_change_relocks_inspect_and_discards_accepted_data():
    at = app()
    at.session_state.wf.set_source('test.csv', sample_bytes())
    at.switch_page('app_pages/01_upload.py').run()
    next(b for b in at.button if b.label == 'Use this dataset').click().run()
    at.switch_page('app_pages/01_upload.py').run()
    at.selectbox(key='separator').select(';').run()
    assert not at.exception
    assert not at.session_state.wf.is_unlocked('inspect')
    assert at.session_state.wf.raw_df is None


def test_confirmed_types_survive_navigation():
    at = app()
    at.session_state.wf.set_source('test.csv', sample_bytes())
    at.switch_page('app_pages/01_upload.py').run()
    frame, _ = read_table('test.csv', sample_bytes())
    schema = schema_for(frame); schema.loc[0, 'Use as'] = 'Text'
    at.session_state.wf.confirm_upload(frame, schema, fingerprint(sample_bytes(), at.session_state.wf.upload_options), 'Auto')
    at.switch_page('app_pages/02_inspect.py').run()
    at.switch_page('app_pages/01_upload.py').run()
    assert not at.exception
    assert at.dataframe[1].value['Use as'].iloc[0] == 'Text'
    assert not next(b for b in at.button if b.label == 'Use this dataset').disabled


def test_compact_upload_and_empty_state():
    at = app()
    at.switch_page('app_pages/01_upload.py').run()
    assert not any(b.label == 'Use this dataset' for b in at.button)
    at.session_state.wf.set_source('test.csv', sample_bytes())
    at.run()
    assert not at.exception
    assert not at.checkbox and not at.tabs and not at.get('file_uploader')
    assert any(b.label == 'Replace file' for b in at.button)
    assert not any('What this means for your decision' in m.value for m in at.markdown)
    assert at.dataframe[0].value['monthly_inflow'].dtype.kind == 'f'
