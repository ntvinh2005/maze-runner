"""Exercise actual V5.8 matchmaking, strategy inspection and legacy scrubbing."""
import argparse
from pathlib import Path
import sys
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v52_match import verify52


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",default="http://127.0.0.1:8780")
    args=p.parse_args()
    root=args.base+"/workbench/arena3d.html?"
    with sync_playwright() as env:
        browser=env.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1280,"height":800})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))

        def show(file,**settings):
            page.goto(root+urlencode(dict(replay=file,**settings)),wait_until="domcontentloaded")

        show("learned-cooperation.json",at=6,runner=4,camera="follow")
        expect(page.locator("#recording")).to_contain_text("V5.7",timeout=30000)
        expect(page.locator("#activity")).to_contain_text("Rendezvous")
        expect(page.locator("#plan-inspector")).to_be_hidden()
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#runner").select_option("d3")
        page.locator("[name=size]").select_option("17")
        page.locator("#survival-preset").select_option("farming")
        page.locator("#admin").select_option("residual58")
        page.locator("[name=seed]").fill("5805001")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=120000) as req:
            page.locator("#start").click()
        reply=req.value
        assert reply.status==201,reply.text()
        data=reply.json()
        assert data["schema"]==58 and verify52(data)
        assert data["strategy"]["administrator"]
        expect(page.locator("#recording")).to_contain_text("New match")
        assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")
        page.locator("#restart").click()
        page.locator("#plan-inspector summary").click()
        expect(page.locator("#plan-decision")).to_contain_text("No plan-value decision")
        expect(page.locator("#admin-values")).to_have_text("")
        page.locator("#step").click()
        expect(page.locator("#plan-decision")).to_contain_text("Independent goal")
        expect(page.locator("#admin-values")).to_contain_text("Learned adjustment")
        verify=Path("artifacts/v58/verification")
        verify.mkdir(parents=True,exist_ok=True)
        (verify/"browser-match.json").write_text(reply.text(),encoding="utf-8")

        show("hidden-competition.json",reveal="mystery")
        expect(page.locator("#recording")).to_contain_text("V5.8")
        expect(page.locator("#verdict")).to_be_hidden()
        assert page.locator("[data-role=saboteur]").count()==0
        assert not errors,errors
        browser.close()
    print("V5.7 replay, real V5.8 WebGL matchup, inspector scrubbing, Mystery and deterministic reconstruction passed.")


if __name__=="__main__":
    main()
