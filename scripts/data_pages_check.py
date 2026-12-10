from pathlib import Path
from playwright.sync_api import sync_playwright, expect
out=Path('docs/screenshots/data-pages');out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
 b=p.chromium.launch();page=b.new_page(viewport={'width':1440,'height':900});page.goto('http://127.0.0.1:8501');page.get_by_role('button',name='Try with sample data',exact=True).click();page.get_by_role('button',name='Use this dataset',exact=True).click();expect(page.get_by_role('heading',name='Can I trust this data?',exact=True)).to_be_visible()
 page.wait_for_function('document.querySelector("[data-testid=stApp]").getAttribute("data-test-script-state")==="notRunning"');page.evaluate('document.fonts.ready');page.screenshot(path=str(out/'inspect-1440x900.png'))
 page.get_by_role('button',name='Confirm review and explore',exact=True).click();expect(page.get_by_role('heading',name='What is in this data?',exact=True)).to_be_visible();page.wait_for_function('document.querySelector("[data-testid=stApp]").getAttribute("data-test-script-state")==="notRunning"');expect(page.locator('[data-testid=stException]')).to_have_count(0);page.get_by_role('tab',name='One variable',exact=True).click();page.evaluate('document.fonts.ready');page.screenshot(path=str(out/'explore-1440x900.png'))
 for tab in ['Two variables','Compare by outcome','Correlations']:
  page.get_by_role('tab',name=tab,exact=True).click();expect(page.locator('[data-testid=stException]')).to_have_count(0)
 page.get_by_role('tab',name='Compare by outcome',exact=True).click();expect(page.get_by_text('Choose any column to compare groups.',exact=False)).to_be_visible()
 page.get_by_role('button',name='Continue to define problem',exact=True).click();expect(page.get_by_role('heading',name='What decision should this analysis support?',exact=True)).to_be_visible();print('Browser walkthrough passed; screenshots are 1440x900');b.close()
