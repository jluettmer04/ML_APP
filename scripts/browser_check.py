"""Exercise real uploads and navigation against a running local Streamlit app."""
from io import BytesIO
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openpyxl import Workbook
from playwright.sync_api import sync_playwright, expect
from src.sample import sample_bytes


def upload(page, name, data):
    page.locator('input[type="file"]').set_input_files({'name': name, 'mimeType': 'application/octet-stream', 'buffer': data})


def check():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': 1440, 'height': 1600})
        page.goto('http://127.0.0.1:8501')
        page.get_by_role('button', name='Try with sample data', exact=True).click()
        expect(page.get_by_role('heading', name='Review your dataset')).to_be_visible()
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_disabled()
        print('PASS: Home sample opens an unconfirmed upload', flush=True)
        # First schema: generated finance records, uploaded through the actual file input.
        upload(page, 'arbitrary_1.csv', sample_bytes())
        expect(page.get_by_text('Reviewing: arbitrary_1.csv', exact=True)).to_be_visible()
        page.get_by_role('tab', name='Column types', exact=True).click()
        expect(page.get_by_text('Types are suggestions.', exact=False)).to_be_visible()
        page.get_by_text('I checked the preview, file settings and column types.', exact=True).click()
        page.get_by_role('button', name='Use this dataset', exact=True).click()
        expect(page.get_by_test_id('stAlertContentSuccess')).to_contain_text('Dataset confirmed. Inspect is now unlocked.')
        page.get_by_role('button', name='Continue to Inspect', exact=True).click()
        expect(page.get_by_text('Ready for the next build', exact=False)).to_be_visible()
        page.get_by_role('link', name='01 Upload', exact=True).click()
        expect(page.get_by_role('button', name='Continue to Inspect', exact=True)).to_be_enabled()
        print('PASS: Confirm, unlock Inspect, return with confirmation preserved', flush=True)
        page.get_by_role('tab', name='Column types', exact=True).click()
        editor = page.locator('[data-testid="stDataFrame"]').nth(1).locator('.dvn-scroller')
        editor.dblclick(position={'x': 540, 'y': 52})
        page.get_by_role('listbox').get_by_text('Number', exact=True).click()
        expect(page.get_by_text('record_ref: some values are not finite numbers', exact=False)).to_be_visible()
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_disabled()
        editor.click(position={'x': 540, 'y': 52})
        page.get_by_role('listbox').get_by_text('Text', exact=True).click()
        expect(page.get_by_text('record_ref: some values are not finite numbers', exact=False)).to_have_count(0)
        page.get_by_text('I checked the preview, file settings and column types.', exact=True).click()
        page.get_by_role('button', name='Use this dataset', exact=True).click()
        expect(page.get_by_test_id('stAlertContentSuccess')).to_contain_text('Dataset confirmed. Inspect is now unlocked.')
        print('PASS: Type correction revokes confirmation, rejects invalid numbers, and accepts a correction', flush=True)
        # Second schema: different names, UTF-16, semicolons, decimal commas, zero-padded code.
        upload(page, 'arbitrary_2.csv', 'Kennung;Betrag;Ergebnis\n001;12,50;ja\n002;18,20;nein\n003;20,75;ja'.encode('utf-16'))
        expect(page.get_by_text('Reviewing: arbitrary_2.csv', exact=True)).to_be_visible()
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_disabled()
        expect(page.get_by_text("Decimal mark: ','", exact=False)).to_be_visible()
        expect(page.get_by_text('1 of 11 steps complete', exact=True)).to_have_count(0)
        print('PASS: File replacement resets progress; unseen regional CSV is detected', flush=True)
        # Broken input must replace, rather than expose, the earlier accepted dataset.
        upload(page, 'broken.csv', b'alpha;beta\n1;2\n3')
        expect(page.get_by_text('Row 3 has 1 value', exact=False)).to_be_visible()
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_disabled()
        print('PASS: Broken file blocks confirmation with an actionable message', flush=True)
        # Third schema: real in-memory Excel workbook with multiple sheets.
        book = Workbook(); book.active.title = 'Notes'
        book.active.append(['Read me']); book.active.append(['Use the figures sheet'])
        sheet = book.create_sheet('Figures'); sheet.append(['Zone', 'Estimate', 'Observed'])
        for row in [('West', 120.5, True), ('East', 95.0, False), ('West', 83.5, True)]: sheet.append(row)
        data = BytesIO(); book.save(data)
        upload(page, 'arbitrary_3.xlsx', data.getvalue())
        expect(page.get_by_text('Reviewing: arbitrary_3.xlsx', exact=True)).to_be_visible()
        page.get_by_text('File settings', exact=True).click()
        worksheet = page.get_by_role('combobox', name='Worksheet', exact=True)
        worksheet.fill('Figures')
        worksheet.press('ArrowDown')
        worksheet.press('Enter')
        expect(page.get_by_text('Read worksheet: Figures.', exact=False)).to_be_visible()
        page.get_by_text('I checked the preview, file settings and column types.', exact=True).click()
        page.get_by_role('button', name='Use this dataset', exact=True).click()
        expect(page.get_by_test_id('stAlertContentSuccess')).to_contain_text('Dataset confirmed. Inspect is now unlocked.')
        print('PASS: Excel worksheet selection and confirmation after error recovery', flush=True)
        # Sample selection clears both the prior uploader and prior parsing overrides.
        page.get_by_role('tab', name='Sample datasets', exact=True).click()
        page.get_by_role('button', name='Load sample dataset', exact=True).click()
        expect(page.get_by_text('Reviewing: synthetic_finance.csv', exact=True)).to_be_visible()
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_disabled()
        print('PASS: Switching to a sample resets prior file settings and confirmation', flush=True)
        assert page.locator('[data-testid="stException"]').count() == 0
        page.goto('http://127.0.0.1:8501/train')
        expect(page.get_by_role('button', name='Go to Upload', exact=True)).to_be_visible()
        page.get_by_role('button', name='Go to Upload', exact=True).click()
        expect(page.get_by_role('heading', name='Upload your data', exact=True)).to_be_visible()
        print('PASS: Direct locked route returns to the first incomplete step', flush=True)
        browser.close()


if __name__ == '__main__':
    check()
