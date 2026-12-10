"""Run browser smoke checks against a local V4 Workbench and capture real views."""
import argparse
import json
from pathlib import Path
from statistics import median
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright

SCREENS = {
    "aerial": ("expedition.json", "aerial", 0, 0),
    "glade": ("expedition.json", "glade", 1, 0),
    "corridor": ("expedition.json", "follow", 18, 3),
    "night": ("expedition.json", "glade", 51, 0),
    "creature": ("expedition.json", "director", 21, 3),
    "exit": ("expedition.json", "first", 310, 3),
}


def open_view(page, base, replay, camera, tick, runner=0, quality="medium"):
    query = urlencode(dict(replay=replay,camera=camera,at=tick,runner=runner,quality=quality))
    page.goto(f"{base}/workbench/arena3d.html?{query}",wait_until="domcontentloaded")
    expect(page.locator("#tick")).to_contain_text(f"{tick} /",timeout=15000)
    expect(page.locator("#camera")).to_have_value(camera)
    return page.locator("#viewport canvas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",default="http://127.0.0.1:8766")
    parser.add_argument("--browser",default="msedge")
    parser.add_argument("--out",type=Path,default=Path("artifacts/v4/screens"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    errors, samples = [], {}
    with sync_playwright() as p:
        browser=p.chromium.launch(channel=args.browser,args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport=dict(width=1440,height=960))
        page.on("pageerror",lambda error:errors.append(str(error)))
        for title,case in SCREENS.items():
            canvas=open_view(page,args.base,*case)
            assert canvas.evaluate("c => Boolean(c.getContext('webgl2'))"),title
            page.wait_for_timeout(300)
            page.screenshot(path=args.out/(title+".png"),timeout=20000)
        for quality in ("low","medium","high"):
            canvas=open_view(page,args.base,"expedition.json","aerial",0,quality=quality)
            gpu=canvas.evaluate("""c=>{const g=c.getContext('webgl2'), e=g.getExtension('WEBGL_debug_renderer_info');
                                       return e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):g.getParameter(g.RENDERER)}""")
            frame_samples=[]
            for _ in range(3):
                page.wait_for_timeout(2000)
                frame_samples.append(int(page.locator("#performance").inner_text().split()[0]))
            samples[quality]=dict(samples=frame_samples,median=median(frame_samples),renderer=gpu)
        open_view(page,args.base,"expedition.json","glade",47)
        page.locator("#step").click()
        expect(page.locator("#tick")).to_contain_text("48 /")
        expect(page.locator("#clock")).to_contain_text("dawn")
        page.locator("#crew button").nth(2).click()
        expect(page.locator("#camera")).to_have_value("follow")
        page.locator("#events button").filter(has_text="Glade gates opened").first.click()
        expect(page.locator("#tick")).to_contain_text("72 /")
        page.locator("#play").click()
        expect(page.locator("#tick")).not_to_contain_text("72 /")
        page.locator("#restart").click()
        expect(page.locator("#tick")).to_contain_text("0 /")
        page.locator("#setup").click()
        page.locator("#mode").select_option("v4")
        page.locator("[name=size]").select_option("17")
        page.locator("[name=difficulty]").select_option("calm")
        page.locator("[name=runner]").select_option("teacher")
        page.locator("[name=admin]").select_option("static")
        page.locator("[name=schedule]").select_option("long")
        with page.expect_response(lambda r:r.url.endswith("/api/v4/matches"),timeout=20000) as item:
            page.locator("#start").click()
        assert item.value.status==201
        match=item.value.json()
        assert match["source"]=="simulation" and match["rules"]["size"]==17 and match["seed"]==8104
        assert match["rules"]["daylight"]==60 and match["rules"]["ticks"]==84
        expect(page.locator("#recording")).to_have_text("New match · 8104")
        assert page.request.post(args.base+"/api/v4/matches", data={"runner":"missing"}).status==400
        inventory=page.request.get(args.base+"/api/v4").json()
        legacy=inventory["legacy"][0]
        open_view(page,args.base,legacy,"aerial",0)
        expect(page.locator("#key-label")).to_have_text("Relics")
        page.set_viewport_size(dict(width=414,height=880))
        canvas=open_view(page,args.base,"expedition.json","aerial",0,quality="flat")
        assert canvas.evaluate("c => Boolean(c.getContext('2d'))")
        page.screenshot(path=args.out/"mobile.png")
        assert not errors,errors
        browser.close()
    result=dict(viewport=[1440,960],scope="Paused full arena, 3 samples per preset, headless Edge",fps=samples)
    (args.out.parent/"render-metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))
    print("Browser checks passed for WebGL, legacy/V4 loading, controls, real match generation, and mobile 2D fallback")


if __name__=="__main__":
    main()
