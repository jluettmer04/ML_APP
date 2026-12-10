"""Browser proof using saved real API proposals, not new API calls on rerender."""
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
out=Path('docs/screenshots/agent');out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    b=p.chromium.launch()
    for case,task in [(1,'Classification'),(2,'Regression'),(3,'Clustering')]:
        page=b.new_page(viewport={'width':1440,'height':900})
        page.goto(f'http://localhost:8502/define?case={case}')
        expect(page.get_by_role('heading',name='What decision should this analysis support?',exact=True)).to_be_visible(timeout=30000)
        page.wait_for_function('document.querySelector("[data-testid=stApp]").getAttribute("data-test-script-state")==="notRunning"')
        expect(page.locator('[data-testid=stException]')).to_have_count(0)
        expect(page.get_by_text('Proposed task: '+task,exact=False)).to_be_visible()
        page.get_by_role('button',name='Accept',exact=True).click()
        expect(page.get_by_text('Accepted. Review the controls below before completing this step.',exact=True)).to_be_visible()
        page.wait_for_function('document.querySelector("[data-testid=stApp]").getAttribute("data-test-script-state")==="notRunning"')
        page.evaluate('document.fonts.ready')
        page.evaluate("document.querySelector('[data-testid=stMain]').scrollTo(0,0)")
        page.wait_for_function("document.querySelector('[data-testid=stMain]').scrollTop===0")
        page.screenshot(path=str(out/f'case-{case}-1440x900.png'))
        page.get_by_role('button',name='Confirm problem and continue',exact=True).scroll_into_view_if_needed()
        page.wait_for_timeout(200)
        page.screenshot(path=str(out/f'case-{case}-controls-1440x900.png'))
        page.get_by_role('button',name='Confirm problem and continue',exact=True).click()
        expect(page.get_by_role('heading',name='Prepare',exact=True)).to_be_visible()
        expect(page.locator('[data-testid=stException]')).to_have_count(0)
        page.close()
    b.close()
print('All three real-proposal replays accepted and confirmed in the browser at 1440x900.')
