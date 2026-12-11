"""Verify the new browser matchup, deterministic replay, and historical playback."""
import argparse
from pathlib import Path
import sys
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v52_match import verify52


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",default="http://127.0.0.1:8781")
    opts=p.parse_args()
    arena=opts.base+"/workbench/arena3d.html?"
    with sync_playwright() as env:
        browser=env.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1280,"height":800})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.goto(arena+urlencode(dict(replay="paired-key-escort-accept.json",at=8,runner=1,inspect=1)),
                  wait_until="domcontentloaded")
        expect(page.locator("#recording")).to_contain_text("V5.8",timeout=30000)
        expect(page.locator("#plan-decision")).to_contain_text("Accept")
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#runner").select_option("e6")
        page.locator("[name=size]").select_option("17")
        page.locator("#survival-preset").select_option("farming")
        page.locator("#admin").select_option("timed57")
        page.locator("[name=seed]").fill("5930013")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=120000) as match:
            page.locator("#start").click()
        reply=match.value
        assert reply.status==201,reply.text()
        data=reply.json()
        assert data["schema"]==581 and verify52(data)
        assert data["strategy"]["skills"]["active_ticks"]>0
        expect(page.locator("#recording")).to_contain_text("New match")
        assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")
        page.locator("#restart").click()
        page.locator("#plan-inspector summary").click()
        expect(page.locator("#plan-decision")).to_contain_text("No plan-value decision")
        page.locator("#step").click()
        expect(page.locator("#plan-decision")).to_contain_text("Independent goal")
        export=Path("artifacts/v581/verification")
        export.mkdir(parents=True,exist_ok=True)
        (export/"browser-match.json").write_text(reply.text(),encoding="utf-8")
        assert not errors,errors
        browser.close()
    print("V5.8/V5.8.1 playback, WebGL, inspector scrubbing and real matchup reconstructed.")


if __name__=="__main__":
    main()
