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
    from playwright.sync_api import expect, sync_playwright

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
        page.locator("#disputedOnly").uncheck()
        first_state = page.locator("#ocrCells select").first
        first_state.select_option("OPENED")
        page.locator("#confirmed").check()
        page.locator("#target").fill("2")
        page.locator("#predict").click()
        expect(page.locator("#status")).to_contain_text("R1C1 請填入已刮數字")
        expect(page.locator("#result")).to_be_hidden()

        first_state.select_option("UNCERTAIN")
        page.locator("#confirmed").check()
        page.locator("#predict").click()
        expect(page.locator("#status")).to_contain_text("R1C1 請填入已刮數字")

        for state in page.locator("#ocrCells select").all():
            if state.input_value() != "UNOPENED":
                state.select_option("UNOPENED")
        first = page.locator("#grid input").first
        page.get_by_label("R1C1 人工校正數字").fill("1")
        assert first.input_value() == "1"
        page.locator("#confirmed").check()
        page.locator("#predict").click()
        expect(page.locator("#status")).to_contain_text("R1C1 已確認未刮")
        first.fill("")
        page.locator("#confirmed").check()
        page.locator("#target").fill("2")
        page.locator("#predict").click()
        page.locator("#result").wait_for()
        assert "均勻基準每格 2.50%" in page.locator("#summary").text_content()
        expect(page.locator("#researchPanel summary")).to_have_text("experimental_research_score")
        page.locator("#researchPanel summary").click()
        assert page.locator("#researchRows tr").count() == 40
        page.locator("#jointAssignment").evaluate("(e) => e.parentElement.open = true")
        page.locator("#trace").evaluate("(e) => e.parentElement.open = true")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        expect(page.locator("#researchTop")).to_contain_text("Top-3")
        expect(page.locator("#probabilityEvidence")).to_contain_text("正式機率：每個未知格均為 1/40")
        frozen_url = page.url
        page.reload(wait_until="networkidle")
        expect(page.locator("#summary")).to_contain_text("凍結 Run #")
        page.locator("#actualRow").fill("1")
        page.locator("#actualCol").fill("1")
        page.locator("#resolve").click()
        expect(page.locator("#revealResult")).to_contain_text("Top-3 命中")
        expect(page.locator("#resolve")).to_be_hidden()
        assert page.url == frozen_url
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
