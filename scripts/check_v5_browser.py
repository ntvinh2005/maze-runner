"""Exercise V5 replay, bubbles, mystery reveal, and actual match generation."""
import argparse
import json
from pathlib import Path
from statistics import median
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",default="http://127.0.0.1:8767")
    p.add_argument("--out",type=Path,default=Path("artifacts/v5/screens"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    errors=[]
    with sync_playwright() as automation:
        browser=automation.chromium.launch(channel="msedge",args=["--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1440,"height":960})
        page.on("pageerror",lambda e:errors.append(str(e)))

        def open_scene(name,tick=0,camera="aerial",runner=0,reveal="mystery"):
            q=urlencode(dict(replay=name+".json",at=tick,camera=camera,runner=runner,reveal=reveal))
            page.goto(args.base+"/workbench/arena3d.html?"+q,wait_until="domcontentloaded")
            expect(page.locator("#tick")).to_contain_text(f"{tick} /",timeout=15000)
            assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")

        def scene(name,replay,tick=0,camera="aerial",runner=0,reveal="mystery"):
            open_scene(replay,tick,camera,runner,reveal)
            page.wait_for_timeout(300)
            page.screenshot(path=args.out/(name+".png"),timeout=15000)

        scene("five-inhabitants","team-learned",0,"glade")
        expect(page.locator("#crew button")).to_have_count(5)
        open_scene("conversation",16,"aerial",2)
        bubble=page.locator(".speech-bubble[data-message='30']")
        expect(bubble).to_be_visible()
        expect(bubble).to_have_text("EmberGot it.")
        assert 0<=float(bubble.evaluate("e=>parseFloat(e.style.left)"))<=100
        page.locator("#conversation summary").click()
        expect(page.locator("#transcript")).to_contain_text("reply to #26")
        page.screenshot(path=args.out/"conversation.png")
        page.locator("#step").click()
        expect(page.locator("#transcript")).to_contain_text("Mica heard T17")
        page.locator("#restart").click()
        expect(bubble).to_have_count(0)
        expect(page.locator("#transcript")).not_to_contain_text("reply to #26")
        scene("guardian","guardian",95,"director",0)
        expect(page.locator("#caption")).to_contain_text("restrained")
        scene("climber","climber",24,"follow",3)
        scene("night","sprinter",51,"glade",2)
        open_scene("hidden",0)
        expect(page.locator("#verdict")).to_be_hidden()
        expect(page.locator("#verdict")).not_to_contain_text("Ember")
        page.locator("#mystery").click()
        expect(page.locator("#verdict")).to_contain_text("Ember is the Saboteur")
        page.locator("#mystery").click()
        expect(page.locator("#verdict")).to_be_hidden()
        scene("reveal","hidden",82,"aerial")
        expect(page.locator("#verdict")).to_contain_text("Ember is the Saboteur")
        page.locator("#setup").click()
        page.locator("#mode").select_option("hidden")
        page.locator("#runner").select_option("learned")
        page.locator("#saboteur").select_option("learned")
        page.locator("#admin").select_option("static")
        page.locator("[name=size]").select_option("17")
        page.locator("[name=difficulty]").select_option("calm")
        with page.expect_response(lambda r:r.url.endswith("/api/v5/matches"),timeout=25000) as pending:
            page.locator("#start").click()
        assert pending.value.status==201
        result=pending.value.json()
        assert result["schema"]==5 and result["rules"]["mode"]=="hidden" and len(result["characters"])==5
        expect(page.locator("#recording")).to_have_text("New match · 8104")
        assert page.request.post(args.base+"/api/v5/matches",data={"mode":"hidden","population":4}).status==400
        open_scene("expedition",0)
        expect(page.locator("#crew button")).to_have_count(4)
        expect(page.locator("#conversation")).to_be_hidden()
        open_scene("field",0)
        samples=[]
        for i in range(3):
            page.wait_for_timeout(2000)
            samples.append(int(page.locator("#performance").inner_text().split()[0]))
        render=page.locator("#viewport canvas").evaluate("""c=>{const g=c.getContext('webgl2'),
           e=g.getExtension('WEBGL_debug_renderer_info');return g.getParameter(e?e.UNMASKED_RENDERER_WEBGL:g.RENDERER)}""")
        page.set_viewport_size({"width":414,"height":880})
        scene("mobile","conversation",16)
        assert not errors,errors
        browser.close()
    print("V5 browser checks passed")
    data=dict(samples=samples,median=median(samples),mode="paused 25×25 five-agent field, medium",renderer=render,
              resolution=[1440,960])
    (args.out.parent/"render-metrics.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    print(json.dumps(data))


if __name__=="__main__":
    main()
