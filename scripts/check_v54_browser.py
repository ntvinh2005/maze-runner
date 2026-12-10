"""Check WebGL replay, legacy playback and a simulator-backed A3 Matchup."""
import argparse
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",default="http://127.0.0.1:8769")
    args=parser.parse_args()
    with sync_playwright() as engine:
        browser=engine.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":900})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        base=args.base
        arena=base+"/workbench/arena3d.html?"
        catalog=page.request.get(base+"/api/v52").json()
        assert set(("a1","a2","a3")) <= set(catalog["runners"])
        for variant in ("a0","a1","a2","a3"):
            name=f"strategy-{variant}-matched.json"
            path=next(p for p in catalog["recordings"] if p.endswith("/"+name))
            replay=page.request.get(base+"/"+path).json()
            tick,agent=next((i+1,j) for i,f in enumerate(replay["frames"])
                            for j,d in enumerate(f["strategy54"]) if d and (d["decision"] or variant in ("a2","a3"))
                            and i>=14)
            page.goto(arena+urlencode(dict(replay=name,at=tick,runner=agent,camera="follow")),
                      wait_until="domcontentloaded")
            expect(page.locator("#recording")).to_contain_text("V5.4",timeout=20000)
            expect(page.locator("#tick")).to_contain_text(f"{tick} /")
            assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")
            expected="New choice" if replay["frames"][tick-1]["strategy54"][agent]["decision"] else "Following route"
            expect(page.locator("#activity")).to_contain_text(expected)
        page.locator("#play").click()
        page.wait_for_timeout(2200)
        print(page.locator("#performance").text_content())
        page.goto(arena+urlencode(dict(replay="loyal-baseline.json",at=64)),wait_until="domcontentloaded")
        expect(page.locator("#tick")).to_contain_text("64 /",timeout=20000)
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#runner").select_option("a3")
        page.locator("#admin").select_option("static")
        page.locator("#survival-preset").select_option("strong-night")
        page.locator("[name=size]").select_option("17")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=60000) as pending:
            page.locator("#start").click()
        response=pending.value
        assert response.status==201,response.text()
        data=response.json()
        assert data["strategic_experiment"]["variant"]=="a3"
        folder=Path("artifacts/v54/verification")
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"browser-generated.json").write_text(response.text(),encoding="utf-8")
        expect(page.locator("#recording")).to_contain_text("New match")
        assert not errors,errors
        browser.close()
    print("Four strategic recordings, legacy replay, and real A3 Matchup passed")


if __name__=="__main__":
    main()
