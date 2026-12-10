"""Run against a live local app: capture the five requested states at both widths."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import sync_playwright, expect
from src.sample import sample_bytes


def settled(page):
    page.locator('[data-testid="stStatusWidget"]').wait_for(state='hidden', timeout=30000)
    page.evaluate('document.fonts.ready')
    assert page.locator('[data-testid="stException"]').count() == 0


def capture(phase):
    output = Path('docs/screenshots') / phase
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for width in (1440, 800):
            for state in ('home', 'upload-empty', 'upload-data', 'upload-broken', 'locked'):
                context = browser.new_context(viewport={'width': width, 'height': 2000 if state == 'upload-data' else 1100}, device_scale_factor=1)
                page = context.new_page()
                url = 'http://127.0.0.1:8501' + ('/train' if state == 'locked' else '/upload' if state.startswith('upload') else '')
                page.goto(url)
                page.get_by_role('heading', level=1).wait_for()
                settled(page)
                if state in ('upload-data', 'upload-broken'):
                    page.locator('input[type="file"]').set_input_files({
                        'name': 'generated_finance.csv' if state == 'upload-data' else 'broken.csv',
                        'mimeType': 'text/csv',
                        'buffer': sample_bytes() if state == 'upload-data' else b'field_a,field_b\n100,open\n200\n',
                    })
                    if state == 'upload-data':
                        page.get_by_text('Review your dataset', exact=True).wait_for()
                    else:
                        page.get_by_text('Row 3 has 1 value, but the header has 2 columns.', exact=False).wait_for()
                    settled(page)
                    if state == 'upload-data' and phase == 'after':
                        page.get_by_text('I checked the preview, file settings and column types.', exact=True).click()
                        expect(page.get_by_role('button', name='Use this dataset', exact=True)).to_be_enabled()
                        settled(page)
                if state == 'locked':
                    page.get_by_role('button', name='Go to Upload', exact=True).wait_for()
                assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
                page.screenshot(path=str(output / f'{state}-{width}.png'), full_page=True)
                print(f'Captured {state} at {width}px', flush=True)
                context.close()
        browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('phase', choices=['before', 'after'])
    capture(parser.parse_args().phase)
