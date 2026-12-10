"""Verify V5.2 match generation, real crop/sleep state and legacy playback."""
import argparse
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",default="http://127.0.0.1:8768")
    p.add_argument("--out",type=Path,default=Path("artifacts/v52/screens"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    errors=[]
    with sync_playwright() as automation:
        browser=automation.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":960})
        page.on("pageerror",lambda e:errors.append(str(e)))

        def get(name):
            res=page.request.get(args.base+"/artifacts/v52/recordings/"+name+".json")
            assert res.ok, name
            return res.json()

        def scene(name,tick,camera,runner=0,caption=None,screenshot=None):
            filename=name if name.endswith(".json") else name+".json"
            q=urlencode(dict(replay=filename,at=tick,camera=camera,runner=runner))
            page.goto(args.base+"/workbench/arena3d.html?"+q,wait_until="domcontentloaded")
            expect(page.locator("#tick")).to_contain_text(f"{tick} /",timeout=15000)
            assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")
            if caption:
                expect(page.locator("#activity")).to_contain_text(caption)
            if screenshot:
                page.wait_for_timeout(270)
                page.screenshot(path=args.out/(screenshot+".png"),timeout=17000)

        plot=get("farming-teacher")
        harvest=next(e for e in plot["events"] if e["kind"]=="harvest" and e["added"]>0)
        scene("farming-teacher",harvest["tick"],"farm",harvest["runner"])
        expect(page.locator("#crop-status li")).to_have_count(3)
        page.locator("#step").click()
        expect(page.locator("#crop-status li").nth(harvest["plot"])).to_contain_text("harvested")
        page.screenshot(path=args.out/"harvest.png",timeout=17000)
        sleeper=next(e for e in plot["events"] if e["kind"]=="sleep")
        scene("farming-teacher",sleeper["tick"]+1,"shelter",sleeper["runner"],"Sleeping","sleep")
        aid=get("ration-assistance")
        delivery=next(e for e in aid["events"] if e["kind"]=="give_food")
        scene("ration-assistance",delivery["tick"]+1,"glade",delivery["receiver"],"1 ration","assistance")
        page.locator("#step").click()
        expect(page.locator("#activity")).to_contain_text("0 ration")
        night=get("strong-night-teacher")
        dusk=next(e for e in night["events"] if e["kind"]=="gates_closed")
        scene("strong-night-teacher",dusk["tick"],"aerial",screenshot="strong-night")
        expect(page.locator("#clock")).to_contain_text("dawn")
        hidden=get("warden-scripted")
        scene("warden-scripted",0,"aerial")
        expect(page.locator("#verdict")).to_be_hidden()
        page.locator("#mystery").click()
        expect(page.locator("#verdict")).to_contain_text("is the Warden")
        scene("warden-scripted",hidden["outcome"]["ticks"],"aerial",screenshot="warden")
        expect(page.locator("#verdict")).to_contain_text("is the Warden")
        page.locator("#setup").click()
        page.locator("#mode").select_option("survival")
        page.locator("#survival-preset").select_option("farming")
        page.locator("#runner").select_option("teacher")
        page.locator("#admin").select_option("static")
        page.locator("[name=size]").select_option("17")
        with page.expect_response(lambda r:r.url.endswith("/api/v52/matches"),timeout=25000) as pending:
            page.locator("#start").click()
        assert pending.value.status==201
        result=pending.value.json()
        assert result["schema"]==52 and result["rules"]["farming"] and len(result["characters"])==5
        expect(page.locator("#recording")).to_have_text("New match · 8104")
        fps={}
        for name,when in (("farming-teacher",0),("large-night-teacher",97)):
            scene(name,when,"aerial",screenshot="large-maze" if when else None)
            page.locator("#play").click()
            page.wait_for_timeout(3800)
            fps[name]=page.locator("#performance").text_content()
        escape=get("learned-escape")["outcome"]
        assert escape["success"] and escape["escaped"]==5
        scene("learned-escape",escape["ticks"],"aerial",screenshot="learned-escape")
        scene("team-learned",0,"aerial")
        expect(page.locator("#survival-panel")).to_be_hidden()
        scene("expedition",0,"aerial")
        expect(page.locator("#crew button")).to_have_count(4)
        assert not errors,errors
        browser.close()
    print("V5.2 browser checks passed for state panels, farm, sleep, aid, night, Warden, Matchup, and legacy replay")
    print("Edge software-WebGL process, medium aerial playback:", fps)


if __name__=="__main__":
    main()
