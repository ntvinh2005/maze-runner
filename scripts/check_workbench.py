"""Browser smoke test against a running workbench, with actual screenshots."""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",default="http://127.0.0.1:8765")
    parser.add_argument("--browser",default="msedge")
    parser.add_argument("--out",default="artifacts/screenshots")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.browser)
        page = browser.new_page(viewport={"width":1440,"height":950},accept_downloads=True)
        errors = []
        page.on("pageerror",lambda err: errors.append(str(err)))
        page.goto(args.base,wait_until="networkidle")
        page.get_by_text("Selected field of view").wait_for()
        page.locator("#agents [data-agent='1']").click()
        assert "Fen" in page.locator("#inspection h3").text_content()
        page.locator("#vision").check()
        page.locator("#step").click()
        assert page.locator("#tick").text_content().startswith("1 /")
        page.locator("#play").click()
        page.wait_for_function("Number(document.querySelector('#scrub').value)>1")
        page.locator("#play").click()
        puzzle = page.locator("#markers button").filter(has_text="puzzle")
        puzzle.click()
        assert "unlocked" in page.locator("#stinger").text_content().lower()
        page.locator("#vision").uncheck()
        page.screenshot(path=out/"arena-desktop.png",full_page=True)
        with page.expect_download() as info:
            page.locator("#export").click()
        assert info.value.suggested_filename.endswith(".png")
        page.locator("#cinema").click()
        assert page.locator("body").evaluate("b=>b.classList.contains('cinema')")
        page.keyboard.press("Escape")
        if page.locator("body").evaluate("b=>b.classList.contains('cinema')"):
            page.evaluate("document.exitFullscreen()")
        page.locator("nav").get_by_text("Training lab").click()
        page.get_by_text("Training batch escape",exact=True).wait_for()
        page.screenshot(path=out/"training-lab.png",full_page=True)
        page.locator("nav").get_by_text("Evolution").click()
        page.locator("#meta-1").get_by_text("learned:",exact=False).wait_for()
        page.locator("#compare-play").click()
        page.wait_for_function("Number(document.querySelector('#compare-tick').value)>0")
        page.locator("nav").get_by_text("Tournament").click()
        page.locator("[data-match='2-2']").click()
        assert "Episodes" in page.locator("#match").text_content()
        page.locator("nav").get_by_text("Observatory").click()
        page.get_by_text("Plate participants",exact=True).wait_for()
        page.locator("nav").get_by_role("link",name="Arena",exact=True).click()
        page.route("**/artifacts/replays/balance/1-2/**",lambda request: request.fulfill(
            status=200,content_type="application/json",body="{}"))
        path = page.locator("#replays option").evaluate_all(
            "options=>options.find(o=>o.value.includes('/balance/1-2/')).value")
        page.locator("#replays").select_option(path)
        page.get_by_role("alert").wait_for(timeout=4000)
        assert "unsupported replay schema" in page.get_by_role("alert").text_content()
        page.unroute_all()
        path=page.locator("#replays option").evaluate_all("options=>options.find(o=>o.value.includes('/showcase/')).value")
        page.locator("#replays").select_option(path)
        page.locator("#agents [data-agent='1']").wait_for()
        page.set_viewport_size({"width":390,"height":844})
        page.screenshot(path=out/"arena-mobile.png",full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth<=390")
        empty = browser.new_page()
        empty.route("**/api/artifacts",lambda request: request.fulfill(
            status=200,content_type="application/json",body='{"replays":[],"runs":[]}'))
        empty.goto(args.base)
        empty.get_by_text("No recordings found.",exact=False).wait_for()
        assert not errors,errors
        print("Workbench browser checks passed. Screenshots:",out)
        browser.close()


if __name__=="__main__":
    main()

