"""Open real V5.3 recordings and submit generation choices to the simulator."""
import argparse
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import expect,sync_playwright


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",default="http://127.0.0.1:8768")
    parser.add_argument("--out",type=Path,default=Path("artifacts/v53/screens"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as p:
        browser=p.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":960})
        errors=[]
        page.on("pageerror",lambda err:errors.append(str(err)))
        index=page.request.get(args.base+"/api/v52").json()

        def open_scene(name,tick,mode):
            q=urlencode(dict(replay=name+".json",at=tick,camera=mode))
            page.goto(args.base+"/workbench/arena3d.html?"+q,wait_until="domcontentloaded")
            expect(page.locator("#tick")).to_contain_text(f"{tick} /",timeout=20000)
            assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")

        for name,event,camera in (("loyal-survival","return_before_dusk","glade"),("night-pursuit","pursuit_burst","director")):
            path=next(s for s in index["recordings"] if s.endswith("/"+name+".json"))
            replay=page.request.get(args.base+"/"+path).json()
            tick=next((e["tick"] for e in replay["events"] if e["kind"]==event),0)
            open_scene(name,tick,camera)
            expect(page.locator("#recording")).to_contain_text("V5.3")
            page.screenshot(path=args.out/(name+".png"))
        page.locator("#play").click()
        page.wait_for_timeout(3600)
        fps=page.locator("#performance").text_content()

        open_scene("warden-witnessed",233,"aerial")
        expect(page.locator("#verdict")).to_contain_text("Exposed at T233")
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#runner").select_option("evolution-ppo")
        page.locator("#admin").select_option("static")
        page.locator("#survival-preset").select_option("predator-night")
        page.locator("[name=predator]").select_option("coverage")
        page.locator("[name=size]").select_option("17")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=45000) as pending:
            page.locator("#start").click()
        assert pending.value.status==201
        response=pending.value.json()
        assert response["rules"]["predator"]=="coverage" and "V5.3 PPO" in response["policies"]["runner"]
        expect(page.locator("#recording")).to_contain_text("New match")
        if "evolution-admin" in index["admins"] and "evolution-warden" in index["wardens"]:
            page.locator("#setup").click()
            page.locator("#mode").select_option("warden")
            page.locator("#runner").select_option("rebalanced")
            page.locator("#saboteur").select_option("evolution-warden")
            page.locator("#admin").select_option("evolution-admin")
            page.locator("#survival-preset").select_option("farming")
            with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=45000) as pending:
                page.locator("#start").click()
            response=pending.value.json()
            assert pending.value.status==201 and len(response["initial"]["access_keys"])==2
            assert response["rules"]["training_modules"] and response["layout"]["slots"]
            assert "V5.3" in response["spectator"]["hidden_policy"] and "V5.3" in response["policies"]["admin"]
        assert not errors,errors
        browser.close()
    print("V5.3 WebGL, legacy replay and generation matchup checks passed. Night replay:",fps)


if __name__=="__main__":
    main()
