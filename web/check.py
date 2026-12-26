"""Smoke-test the built page with Playwright against a local development server."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path(os.environ.get("SCREENSHOTS", "site/screenshots"))
out.mkdir(exist_ok=True, parents=True)
base = os.environ.get("DASHBOARD", "http://127.0.0.1:3972/")
with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM") or None, args=["--no-sandbox"]
    )
    for device, width in [("desktop", 1440), ("mobile", 390)]:
        page = browser.new_page(
            viewport={"width": width, "height": 1024}, device_scale_factor=1
        )
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(base)
        page.evaluate("document.fonts.ready")

        def capture(view):
            assert page.evaluate("document.body.scrollWidth <= innerWidth"), view
            page.screenshot(
                path=out / (device + "-" + view + ".png"), full_page=view != "demo"
            )

        capture("overview")
        page.get_by_text("PR", exact=True).click()
        assert page.locator("#curvetitle").inner_text() == "Precision-recall"
        page.get_by_text("ROC", exact=True).click()
        page.get_by_text("View all").click()
        assert page.locator("dialog .bar").count() == 19
        page.keyboard.press("Escape")
        page.locator(".try").click()
        capture("demo")
        score = page.locator("#score").inner_text()
        page.locator("#field0").select_option(value="1")
        assert score != page.locator("#score").inner_text()
        page.keyboard.press("Escape")
        page.locator('nav [href="#trials"]').click()
        page.locator("#rows").wait_for()
        assert page.locator("#rows tr").count() == 30
        page.locator("#rows tr").first.click()
        assert page.locator("dialog").is_visible()
        page.keyboard.press("Escape")
        page.locator("#filter").select_option(label="Manual grid")
        assert page.locator("#rows tr").count() == 8
        with page.expect_download() as downloaded:
            page.get_by_text("Export JSON").click()
        assert downloaded.value.suggested_filename.endswith(".json")
        page.locator("#filter").select_option(index=0)
        page.locator("#sort").select_option(index=1)
        capture("trials")
        page.locator('nav [href="#threshold"]').click()
        page.locator("#slider").wait_for()
        capture("threshold")
        assert page.locator("#slider").input_value() == "23"
        page.locator("#slider").fill("50")
        assert "227" in page.locator("#story").inner_text()
        page.locator("#model").select_option("baseline")
        assert page.locator("#slider").input_value() == "69"
        assert not errors, errors
        page.close()
        print(device, "passed")
    browser.close()
