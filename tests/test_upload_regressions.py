"""Regression tests written before fixing A1–A5."""
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from src.dataio import ReadOptions, read_table, schema_for, infer_role
from src.sample import sample_bytes
from src.state import WorkflowState

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('widget,value', [('separator', ','), ('decimal', '.'), ('encoding', 'utf-8-sig'), ('missing_tokens', 'NA;N/A;NULL;null;extra')])
def test_a1_nondefault_settings_survive_home_and_upload(widget, value):
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=20).run()
    at.session_state.wf.set_source('my_file.csv', sample_bytes())
    at.switch_page('app_pages/01_upload.py').run()
    if widget == 'missing_tokens':
        at.text_input(key=widget).set_value(value).run()
    else:
        at.selectbox(key=widget).select(value).run()
    # Supports the old checkbox flow solely to expose the original persistence bug.
    if at.checkbox:
        at.checkbox[0].check().run()
    next(b for b in at.button if b.label == 'Use this dataset').click().run()
    assert at.session_state.wf.is_complete('upload')
    before = at.session_state.wf.raw_df.copy(deep=True)
    for _ in range(2):
        at.switch_page('app_pages/00_home.py').run()
        at.switch_page('app_pages/01_upload.py').run()
        assert not at.exception
        assert at.session_state.wf.is_complete('upload'), 'Navigation invalidated a confirmed upload'
        pd.testing.assert_frame_equal(at.session_state.wf.raw_df, before)
        assert any(p.proto.text == '1 of 11 steps complete' for p in at.sidebar.get('progress'))


@pytest.mark.parametrize('payload,columns,rows', [
    (b'amount,,group\n12,yes,A\n13,no,B', ['amount', 'Column_2', 'group'], 2),
    (b'amount,amount,amount_2\n1,2,3', ['amount', 'amount_3', 'amount_2'], 1),
    (b'a,b,\n1,2,\n3,4,', ['a', 'b'], 2),
    (b'a,b\n1,2,\n3,4,,', ['a', 'b'], 2),
])
def test_a2_common_file_repairs_are_reported(payload, columns, rows):
    frame, notes = read_table('ordinary.csv', payload)
    assert list(frame) == columns
    assert len(frame) == rows
    assert any(any(word in note.lower() for word in ['named', 'renamed', 'trailing']) for note in notes)
    assert frame.iloc[0, 0] in ('1', '12')


def test_a3_common_missing_markers_are_empty_by_default():
    values = ['NaN', 'nan', 'None', '?', '-', '#N/A']
    payload = 'measure,marker\n' + '\n'.join(f'{i},{value}' for i, value in enumerate(values))
    frame, _ = read_table('markers.csv', payload.encode())
    assert frame.marker.isna().all()
    assert frame.measure.notna().all()


@pytest.mark.parametrize('values,role', [
    (['$1,234.50', '$2,345.60', '$3,456.70'], 'Number'),
    (['€1.234,50', '€2.345,60', '€3.456,70'], 'Number'),
    (['12.5%', '20%', '31.5%'], 'Number'),
    (['1 234.50', '2 345.60', '3 456.70'], 'Number'),
    (['01/31/2024', '02/29/2024', '03/31/2024'], 'Date'),
    (['31.01.2024', '29.02.2024', '31.03.2024'], 'Date'),
])
def test_a4_financial_numbers_and_dates_are_not_identifiers(values, role):
    series = pd.Series(values * 4 if role == 'Number' else values)
    assert infer_role(series) == role
    # Unique values must not change these semantic types to Identifier.
    if role == 'Date':
        assert infer_role(pd.Series([f'{d:02d}/01/2024' for d in range(1, 12)])) == 'Date'


def test_a4_ambiguous_date_order_requires_a_user_choice():
    from src.dataio import build_typed_frame, role_errors
    frame = pd.DataFrame({'when': ['01/02/2024', '03/04/2024']})
    schema = schema_for(frame)
    assert schema['Use as'].iloc[0] == 'Date'
    assert any('date order' in e.lower() for e in role_errors(frame, schema))
    first = build_typed_frame(frame, schema, date_orders={'when': 'Month first'})
    second = build_typed_frame(frame, schema, date_orders={'when': 'Day first'})
    assert first.when.iloc[0] == pd.Timestamp('2024-01-02')
    assert second.when.iloc[0] == pd.Timestamp('2024-02-01')


def test_a5_confirmed_data_has_a_separate_typed_frame():
    frame = pd.DataFrame({'sum': ['$1,234.50', '$2,345.60', '$3,456.70'], 'share': ['12.5%', '20%', '31.5%'], 'day': ['01/31/2024', '02/29/2024', '03/31/2024'], 'code': ['001', '002', '003']})
    schema = schema_for(frame)
    wf = WorkflowState(); wf.set_source('anything.csv', b'example')
    wf.confirm_upload(frame, schema, 'confirmed', 'Auto')
    pd.testing.assert_frame_equal(wf.raw_df, frame)
    assert pd.api.types.is_numeric_dtype(wf.typed_df['sum'])
    assert wf.typed_df['sum'].tolist() == [1234.5, 2345.6, 3456.7]
    assert wf.typed_df['share'].tolist() == [.125, .2, .315]
    assert pd.api.types.is_datetime64_any_dtype(wf.typed_df['day'])
    assert wf.typed_df['code'].tolist() == ['001', '002', '003']
    wf.invalidate_from('upload')
    assert wf.typed_df is None


def test_ambiguous_date_ui_blocks_confirmation_and_preserves_choice():
    import hashlib
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=20).run()
    at.session_state.wf.set_source('dates.csv', b'when,amount\n01/02/2024,4\n03/04/2024,5\n05/06/2024,6')
    at.switch_page('app_pages/01_upload.py').run()
    assert next(b for b in at.button if b.label == 'Use this dataset').disabled
    key = 'date_order_' + hashlib.sha256(b'when').hexdigest()[:12]
    at.selectbox(key=key).select('Day first').run()
    assert not next(b for b in at.button if b.label == 'Use this dataset').disabled
    next(b for b in at.button if b.label == 'Use this dataset').click().run()
    assert at.title[0].value == 'Can I trust this data?'
    assert at.session_state.wf.analysis_df.when.iloc[0] == pd.Timestamp('2024-02-01')
    at.switch_page('app_pages/00_home.py').run()
    at.switch_page('app_pages/01_upload.py').run()
    assert at.session_state.wf.is_complete('upload')
    assert at.selectbox(key=key).value == 'Day first'


def test_excel_nonfirst_sheet_survives_navigation():
    from io import BytesIO
    from openpyxl import Workbook
    book = Workbook(); book.active.title = 'Notes'; book.active.append(['note']); book.active.append(['example'])
    sheet = book.create_sheet('Numbers'); sheet.append(['value']); sheet.append([12]); sheet.append([13]); sheet.append([14])
    output = BytesIO(); book.save(output)
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=20).run()
    at.session_state.wf.set_source('book.xlsx', output.getvalue())
    at.switch_page('app_pages/01_upload.py').run()
    at.selectbox(key='sheet').select('Numbers').run()
    next(b for b in at.button if b.label == 'Use this dataset').click().run()
    at.switch_page('app_pages/00_home.py').run()
    at.switch_page('app_pages/01_upload.py').run()
    assert not at.exception and at.session_state.wf.is_complete('upload')
    assert at.selectbox(key='sheet').value == 'Numbers'
    assert at.session_state.wf.analysis_df.value.tolist() == [12, 13, 14]


def test_unique_decorated_numbers_never_become_identifiers():
    for values in [[f'${1000 + i:,}.50' for i in range(12)], [f'{i + 1}%' for i in range(12)], [f'{1000 + i:,}' for i in range(12)]]:
        assert infer_role(pd.Series(values)) == 'Number'


def test_excel_headers_are_repaired_without_losing_values():
    from io import BytesIO
    from openpyxl import Workbook
    book = Workbook(); sheet = book.active
    sheet.append(['value', None, 'value']); sheet.append([1, 2, 3]); sheet.append([4, 5, 6])
    output = BytesIO(); book.save(output)
    frame, notes = read_table('ordinary.xlsx', output.getvalue())
    assert list(frame) == ['value', 'Column_2', 'value_2']
    assert frame.iloc[0].tolist() == [1, 2, 3]
    assert any('Named blank' in n for n in notes) and any('Renamed duplicate' in n for n in notes)


def test_date_convention_still_needs_confirmation_for_equal_month_day():
    from src.dataio import role_errors
    frame = pd.DataFrame({'day': ['01/01/2024', '02/02/2024']})
    assert any('date order' in e for e in role_errors(frame, schema_for(frame)))


def test_invalid_date_preview_preserves_the_original_values():
    from src.dataio import build_typed_frame
    frame = pd.DataFrame({'day': ['31.01.2024', 'not a date']})
    schema = schema_for(frame); schema['Use as'] = 'Date'
    preview = build_typed_frame(frame, schema, strict=False)
    assert preview.day.tolist() == frame.day.tolist()
