"""Check WebGL, negotiated speech, mystery scrubbing and real matchmaking."""
import argparse
from pathlib import Path
import sys
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v52_match import verify52


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",default="http://127.0.0.1:8772")
    args=cli.parse_args()
    root=args.base+"/workbench/arena3d.html?"
    with sync_playwright() as eng:
        browser=eng.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1280,"height":800})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))

        def open_replay(name,**options):
            page.goto(root+urlencode(dict(replay=name,**options)),wait_until="domcontentloaded")

        open_replay("learned-cooperation.json",at=6,runner=4,camera="follow")
        expect(page.locator("#recording")).to_contain_text("V5.7",timeout=25000)
        expect(page.locator("#tick")).to_contain_text("6 / 99")
        expect(page.locator("#activity")).to_contain_text("Rendezvous")
        assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")
        assert page.locator(".runner-badge").count()==5
        page.locator("#conversation summary").click()
        expect(page.locator("#conversation")).to_contain_text("Count me in.")
        page.locator("#restart").click()
        expect(page.locator("#conversation")).not_to_contain_text("Count me in.")
        expect(page.locator("#speed")).to_have_value("1")

        open_replay("hidden-warden.json",at=0,reveal="mystery")
        expect(page.locator("#mystery")).to_have_text("Mystery",timeout=25000)
        assert page.locator("[data-role=saboteur]").count()==0
        expect(page.locator("#verdict")).to_be_hidden()
        role=page.request.get(args.base+"/artifacts/v57/recordings/hidden-warden.json").json()["spectator"]["saboteur"]
        page.locator("#mystery").click()
        expect(page.locator("#mystery")).to_have_text("Director")
        expect(page.locator("[data-role=saboteur]")).to_have_attribute("data-runner",str(role))
        expect(page.locator("#verdict")).to_be_visible()
        page.locator("#mystery").click()
        expect(page.locator("#mystery")).to_have_text("Marked")
        assert page.locator("[data-role=saboteur]").count()==1

        open_replay("large-navigation.json",at=10,camera="aerial")
        expect(page.locator("#recording")).to_contain_text("31 × 31 escape",timeout=25000)
        expect(page.locator("#tick")).to_contain_text("10 /")
        open_replay("encounter-tactical.json",at=44,camera="follow")
        expect(page.locator("#recording")).to_contain_text("V5.6",timeout=25000)
        expect(page.locator("#tick")).to_contain_text("44 /")
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#runner").select_option("macro57")
        page.locator("[name=size]").select_option("17")
        page.locator("#admin").select_option("timed57")
        page.locator("#wall-budget").select_option("8")
        page.locator("#survival-preset").select_option("farming")
        page.locator("[name=seed]").fill("5701103")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=90000) as waiting:
            page.locator("#start").click()
        response=waiting.value
        assert response.status==201,response.text()
        replay=response.json()
        assert replay["schema"]==57 and replay["rules"]["budget"]==8
        assert replay["strategy"]["warnings"]>0
        assert verify52(replay)
        expect(page.locator("#recording")).to_contain_text("New match",timeout=20000)
        verification=Path("artifacts/v57/verification")
        verification.mkdir(parents=True,exist_ok=True)
        (verification/"browser-match.json").write_text(response.text(),encoding="utf-8")
        assert not errors,errors
        print("Real WebGL, negotiated speech, scrub isolation, Mystery/Director/Marked and matchmaking passed.")
        browser.close()


if __name__=="__main__":
    main()
