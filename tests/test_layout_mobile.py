"""Opt-in Chromium acceptance test against a running app and local test database."""
import os
import shutil

import pytest

from test_layout_photo_evidence import grid_image


@pytest.mark.parametrize("width", [320, 390])
def test_photo_first_mobile_flow(width):
    url = os.getenv("LAYOUT_BROWSER_URL")
    if not url:
        pytest.skip("requires local server and Chromium")
    import cv2
    from playwright.sync_api import sync_playwright

    _, image = cv2.imencode(".png", grid_image(5, 8, perspective=True))
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"))
        page = browser.new_page(viewport={"width": width, "height": 900}, ignore_https_errors=True)
        page.goto(url + "/layout", wait_until="networkidle")
        page.locator("#photo").set_input_files({"name": "grid.png", "mimeType": "image/png", "buffer": image.tobytes()})
        page.locator("#grid input").first.wait_for(timeout=60000)
        assert page.locator("#rows").input_value() == "5"
        assert page.locator("#cols").input_value() == "8"
        for field in page.locator("#grid input").all():
            if field.input_value():
                field.fill("")
        page.locator("#confirmed").check()
        page.locator("#target").fill("2")
        page.locator("#predict").click()
        page.locator("#result").wait_for()
        assert "均勻基準每格 2.50%" in page.locator("#summary").text_content()
        page.locator("#jointAssignment").evaluate("(e) => e.parentElement.open = true")
        page.locator("#trace").evaluate("(e) => e.parentElement.open = true")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
