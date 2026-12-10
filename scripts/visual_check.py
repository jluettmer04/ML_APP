"""Capture the current Home and Upload proof at exactly 1440 × 900."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import sync_playwright, expect
from src.sample import sample_bytes

OUTPUT = Path('docs/screenshots/upload-fixes')


def settled(page, table=False):
    if table:
        page.wait_for_function('document.querySelector("[data-testid=stDataFrame] canvas")?.getBoundingClientRect().width > 700')
    page.evaluate('document.fonts.ready')
    page.evaluate('new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')
    assert page.locator('[data-testid="stException"]').count() == 0
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')


def capture():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for state in ('home', 'upload-empty', 'upload-data'):
            page = browser.new_page(viewport={'width': 1440, 'height': 900}, device_scale_factor=1)
            page.goto('http://127.0.0.1:8501' + ('/upload' if state != 'home' else ''))
            page.get_by_role('heading', level=1).wait_for()
            if state == 'upload-data':
                page.locator('input[type="file"]').set_input_files({'name': 'synthetic_finance.csv', 'mimeType': 'text/csv', 'buffer': sample_bytes()})
                expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_enabled()
                settled(page, table=True)
                assert page.locator('input[type="file"]').count() == 0
                assert page.get_by_role('tab').count() == 0
                assert page.get_by_role('checkbox').count() == 0
                for locator in [page.locator('.st-key-file_bar'), page.locator('[data-testid="stMetric"]').last, page.locator('[data-testid="stDataFrame"]').first]:
                    bounds = locator.bounding_box()
                    assert bounds and bounds['y'] >= 0 and bounds['y'] + min(bounds['height'], 160) < 900
                assert page.locator('[data-testid="stMain"]').evaluate('(e)=>e.scrollTop') == 0
            else:
                settled(page)
            sidebar = page.get_by_test_id('stSidebar')
            assert sidebar.get_by_role('link', name='11 Report', exact=True).bounding_box()['y'] < 900
            assert sidebar.get_by_text('Educational decision-support tool.', exact=False).bounding_box()['y'] < 880
            page.screenshot(path=str(OUTPUT / f'{state}-1440x900.png'))
            print(f'PASS: {state} captured at 1440x900; no horizontal overflow or app error', flush=True)
            page.close()
        browser.close()


if __name__ == '__main__':
    capture()
