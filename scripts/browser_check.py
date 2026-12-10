"""Real browser proof: A1 navigation and representative Upload success/error states."""
from io import BytesIO
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openpyxl import Workbook
from playwright.sync_api import sync_playwright, expect
from src.sample import sample_bytes
from src.dataio import DEFAULT_MISSING
from scripts.visual_check import settled, OUTPUT

MISSING_LABEL = 'Treat these values as empty (separated by semicolons)'


def settings_open(page, opened=True):
    expander = page.get_by_test_id('stMain').get_by_test_id('stExpander').filter(has=page.get_by_text('File settings', exact=True))
    details = expander.locator('details')
    if details.evaluate('(e)=>e.open') != opened:
        expander.locator('summary').click()
    expect(details).to_have_js_property('open', opened)
    if opened:
        expect(expander.get_by_test_id('stExpanderDetails')).not_to_have_attribute('inert', '')
    page.evaluate('new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))')
    expander.evaluate('(e)=>Promise.all(e.getAnimations({subtree:true}).map(a=>a.finished.catch(()=>{})))')


def replace(page, name, data):
    page.get_by_role('button', name='Replace file', exact=True).click()
    page.get_by_role('dialog').locator('input[type="file"]').set_input_files({'name': name, 'mimeType': 'application/octet-stream', 'buffer': data})
    expect(page.get_by_role('dialog')).to_have_count(0)
    expect(page.get_by_text(name, exact=True).first).to_be_visible()


def use(page):
    page.get_by_role('button', name='Use this dataset', exact=True).click()
    expect(page.get_by_role('heading', name='Can I trust this data?', exact=True)).to_be_visible()
    expect(page.get_by_test_id('stSidebar').get_by_text('1 of 11 steps complete', exact=True)).to_be_visible()


def edit_missing(page, value):
    field = page.get_by_role('textbox', name=MISSING_LABEL, exact=True)
    settings_open(page)
    field.fill(value)
    field.press('Enter')
    expect(field).to_have_value(value)
    page.wait_for_function('document.querySelector("[data-testid=stApp]").getAttribute("data-test-script-state") === "notRunning"')


def check():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': 1440, 'height': 900})
        page.goto('http://127.0.0.1:8501')
        page.get_by_role('button', name='Start with my data', exact=True).click()
        page.locator('input[type="file"]').set_input_files({'name': 'round_trip.csv', 'mimeType': 'text/csv', 'buffer': sample_bytes()})
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_enabled()
        settled(page, table=True)
        custom = ';'.join([v for v in DEFAULT_MISSING if v] + ['MISSING'])
        edit_missing(page, custom)
        use(page)
        for _ in range(2):
            page.get_by_test_id('stSidebar').get_by_role('link', name='Home', exact=True).click()
            page.get_by_test_id('stSidebar').get_by_role('link', name='01 Upload', exact=True).click()
            expect(page.get_by_test_id('stSidebar').get_by_text('1 of 11 steps complete', exact=True)).to_be_visible()
            expect(page.get_by_text('Confirmed dataset', exact=True)).to_be_visible()
            field = page.get_by_role('textbox', name=MISSING_LABEL, exact=True)
            settings_open(page)
            expect(field).to_have_value(custom)
            settings_open(page, False)
        page.get_by_test_id('stMain').evaluate('(e)=>e.scrollTop=0')
        settled(page, table=True)
        page.screenshot(path=str(OUTPUT / 'a1-return-1440x900.png'))
        print('PASS A1: actual file → change File settings → confirm → Home → Upload twice; setting, data and progress preserved', flush=True)
        edit_missing(page, 'NA;N/A')
        expect(page.get_by_test_id('stSidebar').get_by_text('0 of 11 steps complete', exact=True)).to_be_visible()
        print('PASS: a real settings edit resets the sidebar immediately', flush=True)
        data = 'ref;;amount;amount;percent;day;\n001;A;€1.234,50;€2.345,60;12,5%;31.01.2024;\n002;B;€2.345,60;€3.456,70;20%;29.02.2024;\n003;A;€3.456,70;€4.567,80;31,5%;31.03.2024;'.encode('utf-16')
        replace(page, 'regional.csv', data)
        expect(page.get_by_text("Named blank header 2 'Column_2'.", exact=True).first).to_be_visible()
        expect(page.get_by_text("Renamed duplicate header 'amount' to 'amount_2'.", exact=True).first).to_be_visible()
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_enabled()
        settled(page, table=True)
        use(page)
        print('PASS: repaired regional file, currency, percentages and European dates confirm in one click', flush=True)
        page.get_by_test_id('stSidebar').get_by_role('link', name='01 Upload', exact=True).click()
        replace(page, 'broken.csv', b'alpha;beta\n1;2\n3')
        expect(page.get_by_text('Row 3 has 1 value', exact=False)).to_be_visible()
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_disabled()
        print('PASS: genuinely broken populated rows remain blocked', flush=True)
        book = Workbook(); sheet = book.active; sheet.title = 'Figures'; sheet.append(['Region', 'Value'])
        for row in [('West', 120.5), ('East', 95.0), ('West', 83.5)]: sheet.append(row)
        output = BytesIO(); book.save(output)
        replace(page, 'workbook.xlsx', output.getvalue())
        use(page)
        print('PASS: a real Excel upload recovers from the broken file', flush=True)
        page.get_by_test_id('stSidebar').get_by_role('link', name='01 Upload', exact=True).click()
        replace(page, 'ambiguous.csv', b'when,value\n01/02/2024,4\n03/04/2024,5\n05/06/2024,6')
        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_disabled()
        expect(page.get_by_role('combobox', name='Date order: when', exact=True)).to_have_value('Choose format')
        print('PASS: ambiguous dates ask for an order and block confirmation; explicit choices and worksheet persistence are covered by AppTest', flush=True)
        assert page.locator('[data-testid="stException"]').count() == 0
        browser.close()


if __name__ == '__main__':
    check()
