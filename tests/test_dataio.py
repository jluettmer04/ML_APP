from io import BytesIO
import pandas as pd
import pytest
from openpyxl import Workbook
from src.dataio import ReadOptions, UploadError, read_table, schema_for, role_errors, infer_role, detect_decimal, sheet_names, fingerprint


def test_semicolon_decimal_comma_and_unseen_schema():
    data = 'Depot;Montant;Etat\n001;12,50;ouvert\n002;18,20;fermé\n003;20,75;ouvert\n'.encode()
    frame, notes = read_table('unseen.csv', data)
    assert list(frame) == ['Depot', 'Montant', 'Etat']
    assert frame.Depot.tolist() == ['001', '002', '003']
    assert detect_decimal(frame) == ','
    schema = schema_for(frame, ',')
    assert schema['Use as'].tolist() == ['Category', 'Number', 'Category']
    assert role_errors(frame, schema, ',') == []
    assert "';' separator" in notes[0]


def test_excel_multiple_sheets_and_values():
    book = Workbook(); book.active.title = 'Instructions'
    book.active.append(['Notes']); book.active.append(['Choose the Data sheet'])
    data = book.create_sheet('Data'); data.append(['Lot', 'Value'])
    for row in [('A', 2.5), ('B', 8), ('C', 10.5)]: data.append(row)
    stream = BytesIO(); book.save(stream)
    assert sheet_names(stream.getvalue()) == ['Instructions', 'Data']
    frame, _ = read_table('anything.XLSX', stream.getvalue(), ReadOptions(sheet='Data'))
    assert frame.shape == (3, 2)
    assert frame.Value.tolist() == [2.5, 8, 10.5]


@pytest.mark.parametrize('name,data,match', [
    ('empty.csv', b'', 'empty'),
    ('header.csv', b'a,b\n', 'header'),
    ('broken.csv', b'a,b\n1,2\n3\n', 'Row 3'),
    ('broken_semicolon.csv', b'a;b\n1;2\n3\n', 'Row 3'),
    ('quotes.csv', b'a,b\n"unclosed,2', 'structure'),
    ('duplicate.csv', b'a,a\n1,2', 'repeat'),
    ('blank.csv', b'a,\n1,2', 'blank'),
    ('null.csv', b'a,b\n,\n', 'Every cell'),
    ('fake.xlsx', b'This is not an Excel workbook', 'Excel'),
    ('unsupported.json', b'{"a":1}', 'supported'),
])
def test_bad_input_is_actionable(name, data, match):
    with pytest.raises(UploadError, match=match): read_table(name, data)


def test_quoted_newlines_tabs_unicode_and_encoding():
    frame, _ = read_table('export.tsv', 'Kennung\tNotiz\tWert\n01\t"zwei\nZeilen"\t1\n02\tGröße\t2'.encode('utf-16'))
    assert frame.shape == (2, 3)
    assert frame.Notiz.iloc[0] == 'zwei\nZeilen'
    assert frame.Kennung.iloc[0] == '01'


def test_manual_separator_single_column_and_missing_tokens():
    frame, _ = read_table('values.csv', b'Amount|Code\n1|NA\n2|N/A\n3|X', ReadOptions(delimiter='|', missing=('', 'N/A')))
    assert frame.Code.iloc[0] == 'NA'  # analyst preserves a legitimate category
    assert pd.isna(frame.Code.iloc[1])
    one, notes = read_table('single.csv', b'measure\n100\n200\n300')
    assert one.shape == (3, 1)
    assert any('one column' in note for note in notes)


def test_data_inference_is_advisory_and_overrides_are_validated():
    frame, _ = read_table('mixed.csv', b'unknown_a,unknown_b,unknown_c\n1,yes,2026-01-01\n2,no,2026-01-02\n3,yes,2026-01-03')
    original = frame.copy(deep=True)
    schema = schema_for(frame)
    assert schema['Use as'].tolist() == ['Number', 'Category', 'Date']
    schema.loc[1, 'Use as'] = 'Number'
    assert 'unknown_b' in role_errors(frame, schema)[0]
    pd.testing.assert_frame_equal(frame, original)
    assert infer_role(pd.Series(['0001', '0002', '0003'])) == 'Category'
    assert infer_role(pd.Series([None, None])) == 'Ignore'


def test_nonfinite_numbers_and_all_excluded_are_blocked():
    frame = pd.DataFrame({'field': ['1', 'inf', '3']})
    schema = schema_for(frame); schema['Use as'] = 'Number'
    assert 'finite' in role_errors(frame, schema)[0]
    schema['Use as'] = 'Ignore'
    assert 'at least one' in role_errors(frame, schema)[0]


def test_fingerprint_accounts_for_interpretation():
    assert fingerprint(b'a', ReadOptions()) != fingerprint(b'a', ReadOptions(decimal=','))


def test_row_and_column_limits(monkeypatch):
    monkeypatch.setattr('src.dataio.MAX_ROWS', 2)
    with pytest.raises(UploadError, match='rows'): read_table('large.csv', b'a\n1\n2\n3')
    monkeypatch.setattr('src.dataio.MAX_COLUMNS', 1)
    with pytest.raises(UploadError, match='columns'): read_table('wide.csv', b'a,b\n1,2')
