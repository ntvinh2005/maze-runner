"""Exercise the two economy presets and inspect real V5.2.1 playback."""
import argparse
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8768")
    parser.add_argument("--out", type=Path, default=Path("artifacts/v521/screens"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as automation:
        browser = automation.chromium.launch(channel="msedge", args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width":1440,"height":960})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def scene(replay, tick, camera, runner):
            query = urlencode(dict(replay=f"{replay}.json", at=tick, camera=camera, runner=runner))
            page.goto(args.base+"/workbench/arena3d.html?"+query, wait_until="domcontentloaded")
            expect(page.locator("#tick")).to_contain_text(f"{tick} /", timeout=15000)
            assert page.locator("#viewport canvas").evaluate("c=>Boolean(c.getContext('webgl2'))")

        scene("dusk-to-dawn",67,"shelter",1)
        expect(page.locator("#activity")).to_contain_text("Sleeping")
        page.screenshot(path=args.out/"overnight.png")
        scene("dusk-to-dawn",96,"follow",1)
        expect(page.locator("#activity")).to_contain_text("Awake")
        page.screenshot(path=args.out/"day-two.png")
        scene("exhaustion-recovery",5,"glade",0)
        expect(page.locator("#activity")).to_contain_text("Resting")
        scene("multi-day-farm",193,"farm",0)
        expect(page.locator("#day")).to_have_text("Day 3")
        page.screenshot(path=args.out/"farm-day-three.png")
        scene("learned-strong-night",174,"aerial",3)
        expect(page.locator("#escaped")).to_have_text("5 / 5")
        scene("learned-escape",0,"aerial",0)
        expect(page.locator("#policy")).to_contain_text("Legacy economy")
        scene("warden-witnessed",232,"aerial",1)
        expect(page.locator("#verdict")).to_be_hidden()
        expect(page.locator("#key-label")).to_have_text("Access keys")
        page.locator("#step").click()
        expect(page.locator("#verdict")).to_contain_text("Exposed at T233")
        scene("warden-backup-escape",55,"aerial",2)
        expect(page.locator("#exit")).to_have_text("Open")

        for economy, expected in (("legacy",.77),("balanced",.40)):
            page.locator("#setup").click()
            page.locator("#mode").select_option("survival")
            page.locator("#economy").select_option(economy)
            page.locator("#survival-preset").select_option("farming")
            page.locator("#runner").select_option("teacher" if economy=="legacy" else "rebalanced")
            page.locator("#admin").select_option("static")
            page.locator("[name=size]").select_option("17")
            with page.expect_response(lambda r: r.url.endswith("/api/v52/matches"), timeout=30000) as pending:
                page.locator("#start").click()
            response = pending.value
            assert response.status==201
            rules = response.json()["rules"]
            assert rules["economy"]==economy and rules["awake_energy"]==expected
            expect(page.locator("#policy")).to_contain_text(economy.capitalize()+" economy")
        page.locator("#setup").click()
        page.locator("#mode").select_option("warden")
        page.locator("#runner").select_option("teacher")
        page.locator("#admin").select_option("static")
        with page.expect_response(lambda r: r.url.endswith("/api/v52/matches"), timeout=30000) as pending:
            page.locator("#start").click()
        match = pending.value.json()
        assert pending.value.status==201 and len(match["initial"]["access_keys"])==2
        assert not errors, errors
        browser.close()
    print("V5.2.1 WebGL, replay timeline and both simulator economy presets passed")


if __name__=="__main__":
    main()
