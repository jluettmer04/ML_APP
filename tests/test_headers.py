"""Files with two rows of column names, and columns that mix words and numbers."""
from pathlib import Path
import pandas as pd
import pytest
from src.dataio import ReadOptions, read_table, schema_for, stray_text

ROOT = Path(__file__).resolve().parents[1]
ROWS = ''.join(f'{i},{1000 + 7 * i},{i % 2},{i % 5}\n' for i in range(1, 41))


@pytest.mark.parametrize('top, names, expected', [
    (',X1,X2,Y', 'ref,amount,late,score', ['ref', 'amount', 'late', 'score']),
    ('ref,amount,late,score', 'no.,USD,yes/no,points', ['ref', 'amount', 'late', 'score']),
])
def test_two_header_rows_keep_the_telling_names(top, names, expected):
    frame, notes = read_table('two.csv', f'{top}\n{names}\n{ROWS}'.encode())
    assert list(frame) == expected and len(frame) == 40
    assert any('rows of column names' in n for n in notes)
    assert set(schema_for(frame)['Detected type']) <= {'Identifier', 'Number', 'Category'}


def test_one_header_row_and_word_columns_are_left_alone():
    frame, notes = read_table('one.csv', ('ref,amount,late,score\n' + ROWS).encode())
    assert len(frame) == 40 and not any('rows of column names' in n for n in notes)
    words, _ = read_table('words.csv', b'name,city\nAnna,Rome\nBen,Oslo\nCleo,Bern\nDan,Paris\n')
    assert len(words) == 4
    gaps, _ = read_table('gaps.csv', ('ref,amount,late,score\n1,?,?,?\n' + ROWS).encode())
    assert len(gaps) == 41


def test_mixed_columns_can_be_shown_even_with_the_wrong_header():
    from io import BytesIO
    from streamlit.testing.v1 import AppTest
    output = BytesIO(); pd.DataFrame([[None, 'X1', 'X2'], ['ref', 'amount', 'late']] + [[i, 10 * i, i % 2] for i in range(1, 41)]).to_excel(output, header=False, index=False)
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30).run()
    at.session_state.wf.set_source('two.xlsx', output.getvalue()); at.session_state.wf.update_upload_options(header_row=1)
    at.switch_page('app_pages/01_upload.py').run(); assert not at.exception
    assert any(w.value.startswith('These columns look like numbers') for w in at.warning)
    at.session_state.wf.update_upload_options(header_row=None); at.run(); assert not at.exception
    assert list(at.dataframe[0].value) == ['ref', 'amount', 'late']


def test_stray_words_can_be_treated_as_empty():
    data = ('ref,income\n' + ''.join(f"{i},{'unknown' if i in (3, 9) else 900 + (i * 37) % 400}\n" for i in range(1, 41))).encode()
    frame, _ = read_table('stray.csv', data); assert stray_text(frame['income']) == ['unknown']
    fixed, _ = read_table('stray.csv', data, ReadOptions(missing=('', 'unknown')))
    assert schema_for(fixed).set_index('Column').loc['income', 'Detected type'] == 'Number'
