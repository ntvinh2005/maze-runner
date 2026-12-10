"""Verify the new replay speed, WebGL display and actual Arena matchmaking."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",default="http://127.0.0.1:8771")
    args=p.parse_args()
    with sync_playwright() as engine:
        browser=engine.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1280,"height":800})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        base=args.base
        root=base+"/workbench/arena3d.html?"
        index=page.request.get(base+"/api/v52").json()
        assert {"c0","c1","c2","c3"} <= set(index["runners"])
        gallery=json.loads(Path("artifacts/v56/metrics/replay-gallery.json").read_text(encoding="utf-8"))
        i=gallery["encounter"]["case"]["runner"]
        tick=gallery["encounter"]["intervention"]
        page.goto(root+urlencode(dict(replay="encounter-tactical.json",at=tick,runner=i,camera="follow")),
                  wait_until="domcontentloaded")
        expect(page.locator("#recording")).to_contain_text("V5.6",timeout=25000)
        expect(page.locator("#tick")).to_contain_text(f"{tick} /")
        expect(page.locator("#activity")).to_contain_text("Tactical evasion")
        assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")
        expect(page.locator("#speed")).to_have_value("1")
        # Start near the beginning so the replay cannot end during measurement.
        page.goto(root+urlencode(dict(replay="timed-return.json",at=0)),wait_until="domcontentloaded")
        expect(page.locator("#recording")).to_contain_text("V5.6",timeout=25000)
        page.locator("#play").click()
        page.wait_for_timeout(2250)
        page.locator("#play").click()
        measured=int(page.locator("#tick").text_content().split("/")[0])
        assert 5<=measured<=11,measured
        print("1x advanced",measured,"ticks in 2.25 s",page.locator("#performance").text_content())
        page.goto(root+urlencode(dict(replay="evacuation-carrier.json",at=52)),wait_until="domcontentloaded")
        expect(page.locator("#tick")).to_contain_text("52 /",timeout=25000)
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#runner").select_option("c2")
        page.locator("#admin").select_option("static")
        page.locator("#survival-preset").select_option("strong-night")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=90000) as result:
            page.locator("#start").click()
        reply=result.value
        assert reply.status==201,reply.text()
        data=reply.json()
        assert data["survival_instinct"]["mode"]=="c2"
        out=Path("artifacts/v56/verification/browser-match.json")
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(reply.text(),encoding="utf-8")
        expect(page.locator("#recording")).to_contain_text("New match")
        assert not errors,errors
        browser.close()
    print("V5.6 replay, old replay, and a new simulator match passed.")


if __name__=="__main__":
    main()
