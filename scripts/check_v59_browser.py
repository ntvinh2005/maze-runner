"""Exercise Dawn reporting, topic tabs, actual generation and large-map playback."""
import argparse
import json
from pathlib import Path
import sys

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v52_match import verify52


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",default="http://127.0.0.1:8790")
    p.add_argument("--large",action="store_true")
    opts=p.parse_args()
    arena=opts.base+"/workbench/arena3d.html?"
    with sync_playwright() as env:
        browser=env.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":900})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        def load(query):
            page.goto(arena+query,wait_until="domcontentloaded")
            expect(page.locator("#daily-debrief")).to_be_visible(timeout=60000)
            expect(page.locator("#play")).to_be_enabled(timeout=60000)
        load("replay=expedition-31.json&at=152&camera=director")
        expect(page.locator("#recording")).to_contain_text("V5.9")
        page.locator("#speed").select_option("4")
        page.locator("#play").click()
        report=page.locator("#daily-report")
        expect(report).to_be_visible(timeout=15000)
        expect(page.locator("#tick")).to_have_text("155 / 775")
        assert report.get_by_role("tab").all_text_contents()==[
            "Overview","Mica","Fen","Ember","Nettle","Sable","Administrator"]
        page.get_by_role("tab",name="Fen").click()
        expect(report.get_by_text("Energy ledger")).to_be_visible()
        expect(report.get_by_label("Personal expedition map")).to_be_visible()
        report.get_by_label("Map information").select_option("actual")
        report.get_by_label("Map information").select_option("known")
        expect(report.get_by_text("Social history")).to_be_visible()
        report.get_by_role("button",name="Close debrief").click()
        expect(report).not_to_be_visible()
        expect(page.locator("#play")).to_have_attribute("aria-label","Pause replay")
        page.locator("#play").click()
        page.locator("#daily-debrief").click()
        expect(report.get_by_role("tab",name="Fen")).to_have_attribute("aria-selected","true")
        page.get_by_role("tab",name="Nettle").click()
        first=report.locator(".debrief-event").first
        expect(first).to_be_visible()
        target=int(first.text_content().split()[0][1:])
        first.click()
        expect(report).not_to_be_visible()
        expect(page.locator("#timeline")).to_have_value(str(target))
        page.locator("#daily-debrief").click()
        report.get_by_role("button",name="Continue").click()
        expect(page.locator("#play")).to_have_attribute("aria-label","Play replay")
        page.locator("#timeline").evaluate("(node) => { node.value=310; node.dispatchEvent(new Event('input')); }")
        expect(report).not_to_be_visible()
        assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")

        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#runner").select_option("expedition-c2")
        page.locator("#economy").select_option("activity-based")
        page.locator("#map-size").select_option("17")
        page.locator("#survival-preset").select_option("farming")
        page.locator("#admin").select_option("static")
        page.locator("[name=seed]").fill("6509100")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=180000) as result:
            page.locator("#start").click()
        response=result.value
        assert response.status==201,response.text()
        data=response.json()
        assert data["schema"]==59 and verify52(data)
        assert data["rules"]["economy"]=="activity-based"
        expect(page.locator("#recording")).to_contain_text("New match")
        output=Path("artifacts/v59/browser-check.json")
        proof={"size":data["rules"]["size"],"seed":data["seed"],"digest":data["digest"],
               "frames":len(data["frames"]),"large_fps":{}}
        if opts.large:
            for size in (41,51):
                fname=f"expedition-{size}.json"
                if not (Path("artifacts/v59/recordings")/fname).is_file():
                    fname=f"oracle-{size}-6500002-activity-based.json"
                load(f"replay={fname}&at=48&camera=director&quality=low")
                expect(page.locator("#seed")).to_contain_text(f"{size}×{size}")
                expect(page.locator("#performance")).to_contain_text(" FPS",timeout=20000)
                proof["large_fps"][size]=page.locator("#performance").text_content()
        assert not errors,errors
        output.write_text(json.dumps(proof,indent=2),encoding="utf-8")
        browser.close()
    print("Dawn pause, tab history, seek, WebGL and deterministic actual matchup passed.")


if __name__=="__main__":
    main()
