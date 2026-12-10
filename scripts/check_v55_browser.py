"""Exercise V5.5 replay and real simulator match generation in WebGL."""
import argparse
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",default="http://127.0.0.1:8770")
    args=parser.parse_args()
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":900})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        base=args.base
        root=base+"/workbench/arena3d.html?"
        index=page.request.get(base+"/api/v52").json()
        assert {"b0","b1","b2","b3","b4"} <= set(index["runners"])
        path=next(p for p in index["recordings"] if p.endswith("/evacuation-carrier.json"))
        replay=page.request.get(base+"/"+path).json()
        tick=replay["evacuation"]["funnel"]["unlock"]+1
        page.goto(root+urlencode(dict(replay="evacuation-carrier.json",at=tick,camera="follow")),
                  wait_until="domcontentloaded")
        expect(page.locator("#tick")).to_contain_text(f"{tick} /",timeout=20000)
        expect(page.locator("#recording")).to_contain_text("V5.5")
        expect(page.locator("#activity")).to_contain_text("Exit")
        assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")
        page.locator("#play").click()
        page.wait_for_timeout(2400)
        print(page.locator("#performance").text_content())

        page.goto(root+urlencode(dict(replay="strategy-a2-matched.json",at=13)),wait_until="domcontentloaded")
        expect(page.locator("#tick")).to_contain_text("13 /",timeout=20000)
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#runner").select_option("b3")
        page.locator("#admin").select_option("static")
        page.locator("#survival-preset").select_option("strong-night")
        page.locator("[name=size]").select_option("17")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=60000) as pending:
            page.locator("#start").click()
        response=pending.value
        assert response.status==201,response.text()
        result=response.json()
        assert result["rules"]["explicit_evacuation"] and result["evacuation"]["mode"]=="b3"
        path=Path("artifacts/v55/verification/browser-match.json")
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(response.text(),encoding="utf-8")
        expect(page.locator("#recording")).to_contain_text("New match")
        assert not errors,errors
        browser.close()
    print("V5.5 WebGL, legacy playback and explicit-evacuation Matchup passed")


if __name__=="__main__":
    main()
