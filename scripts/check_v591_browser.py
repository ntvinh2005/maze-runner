"""Verify the Hunger-only Arena, Starvation replay, inspector and actual matchup."""
import argparse
import json
from pathlib import Path
import sys

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v52_match import verify52
from maze.v591 import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",default="http://127.0.0.1:8792")
    p.add_argument("--learned",help="Existing V5.9.1 replay filename")
    opts=p.parse_args()
    arena=opts.base+"/workbench/arena3d.html?"
    with sync_playwright() as env:
        browser=env.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":900})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        def open_replay(query):
            page.goto(arena+query,wait_until="domcontentloaded")
            expect(page.locator("#play")).to_be_enabled(timeout=60000)
            expect(page.locator("#viewport canvas")).to_be_visible(timeout=60000)
        proof=json.loads((ROOT/"recordings"/"starving-to-pantry.json").read_text(encoding="utf-8"))["demonstration"]
        open_replay(f"replay=starving-to-pantry.json&at={proof['starvation_tick']}&runner={proof['runner']}&camera=follow")
        expect(page.locator("#recording")).to_contain_text("V5.9.1")
        expect(page.locator("#energy-row")).to_be_hidden()
        expect(page.locator("#activity")).to_contain_text("Starving")
        expect(page.locator("#satiety-text")).to_have_text("0/100")
        for _ in range(16):
            if page.locator("#satiety").evaluate("m=>m.value")>0:
                break
            page.locator("#step").click()
        assert page.locator("#satiety").evaluate("m=>m.value")>0
        page.locator("#daily-debrief").click()
        report=page.locator("#daily-report")
        report.get_by_role("tab",name="Mica").click()
        expect(report.get_by_text("Starving ticks")).to_be_visible()
        expect(report.get_by_text("Energy ledger")).to_have_count(0)
        report.get_by_role("button",name="Continue").click()
        open_replay("replay=expedition-41.json&at=205&quality=low")
        expect(page.locator("#seed")).to_contain_text("41×41")
        expect(page.locator("#energy-row")).to_be_visible()
        assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")
        if opts.learned:
            open_replay(f"replay={opts.learned}&at=14&inspect=1&camera=director")
            expect(page.locator("#plan-decision")).to_contain_text("Commitment")
            expect(page.locator("#plan-values")).to_contain_text("Interaction")
            open_replay(f"replay={opts.learned}&at=89&camera=director")
            page.locator("#speed").select_option("4")
            page.locator("#play").click()
            expect(report).to_be_visible(timeout=20000)
            expect(page.locator("#tick")).to_have_text("91 / 116")
            page.locator("[data-report-close]").first.click()
            expect(page.locator("#play")).to_have_attribute("aria-label","Pause replay")
            page.locator("#play").click()
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#economy").select_option("hunger-only")
        page.locator("#runner").select_option("born-learned")
        page.locator("#map-size").select_option("17")
        page.locator("#survival-preset").select_option("farming")
        page.locator("#admin").select_option("static")
        page.locator("[name=seed]").fill("82059914")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=180000) as pending:
            page.locator("#start").click()
        response=pending.value
        assert response.status==201,response.text()
        data=response.json()
        assert data["schema"]==591 and verify52(data)
        assert data["rules"]["economy"]=="hunger-only" and data["rules"]["shared_board"]
        expect(page.locator("#recording")).to_contain_text("New match")
        assert not errors,errors
        (ROOT/"browser.json").write_text(json.dumps(dict(seed=data["seed"],frames=len(data["frames"]),
            digest=data["digest"],checkpoint=data["policies"]["checkpoint"]),indent=2),encoding="utf-8")
        browser.close()
    print("Hunger-only HUD, recovery, debrief, legacy WebGL and actual factorized matchup verified.")


if __name__=="__main__":
    main()
