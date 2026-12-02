"""Browser acceptance against a migrated test DB and the local Ollama mock."""

import os
import shutil

import pytest

from test_layout_photo_evidence import grid_image


@pytest.mark.parametrize("width", [320, 390, 1280])
def test_photo_first_mobile_flow(width):
    url = os.getenv("LAYOUT_BROWSER_URL")
    if not url:
        pytest.skip("requires local server and Chromium")
    import cv2
    from playwright.sync_api import expect, sync_playwright

    _, image = cv2.imencode(".png", grid_image(5, 8, perspective=True))
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"))
        page = browser.new_page(viewport={"width": width, "height": 960}, ignore_https_errors=True)
        page.goto(url + "/", wait_until="domcontentloaded")
        expect(page.locator("#modelStatus")).to_contain_text("模型已安裝")
        for rows, cols in [(5,8),(6,10),(8,10),(10,10),(10,16)]:
            page.locator("#rows").fill(str(rows))
            page.locator("#cols").fill(str(cols))
            page.locator("#create").click()
            expect(page.locator(".board-tile")).to_have_count(rows*cols)
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        if width == 390:
            page.locator("#rows").fill("5")
            page.locator("#cols").fill("8")
            page.locator("#manualDimensions").check()
        else:
            page.locator("#manualDimensions").uncheck()
        page.locator("#photo").set_input_files({"name":"grid.png","mimeType":"image/png","buffer":image.tobytes()})
        page.locator("#recognize").click()
        if os.getenv("LAYOUT_BROWSER_DELAYED_MOCK"):
            expect(page.locator("#ocrPhase")).to_contain_text("載入模型")
            expect(page.locator("#ocrBar")).to_have_attribute("value","0")
            if width == 390:
                page.locator("#cancelOCR").click()
                expect(page.locator("#ocrPhase")).to_have_text("辨識已取消")
                expect(page.locator("#ocrBar")).not_to_have_attribute("value","100")
                page.wait_for_function("""async () => !(await (await fetch('/api/v1/layout/recognize/status')).json()).busy""")
                page.locator("#recognize").click()
                page.wait_for_function("""() => {
                    const value=document.querySelector('#ocrBar').value;
                    return value>0 && value<100;
                }""")
                screenshot=os.getenv("LAYOUT_SCREENSHOT_DIR")
                if screenshot:
                    page.screenshot(path=f"{screenshot}/ocr-progress-mock.png")
        expect(page.locator(".board-tile")).to_have_count(40)
        expect(page.locator("#ocrStatus")).to_contain_text("辨識完成")
        expect(page.locator("#ocrBar")).to_have_attribute("value","100")
        expect(page.locator("#boardCounts")).to_contain_text("待確認 1")

        page.locator("#target").fill("39")
        page.locator("#confirmed").check()
        page.locator("#predict").click()
        expect(page.locator("#status")).to_contain_text("R1C1")
        tile=page.get_by_role("button",name="R1C1",exact=True)
        tile.click()
        page.locator("#cellState").select_option("OPENED")
        page.locator("#cellValue").fill("1")
        page.get_by_role("button",name="儲存格子").click()
        expect(tile.locator("span")).to_have_text("1")
        expect(page.locator("#boardCounts")).to_contain_text("待確認 0")
        page.locator("#confirmed").check()
        with page.expect_response(lambda r:r.url.endswith("/layout/predict") and r.ok) as forecast:
            page.locator("#predict").click()
        run=forecast.value.json()
        target=run["target_prediction"]
        expected=[(f"R{c['row']}C{c['col']}",f"T{i}") for i,c in enumerate(target["top5"],1)]
        expect(page.locator(".board-tile.is-candidate")).to_have_count(5)
        assert sorted(page.locator(".is-candidate").evaluate_all(
            "(tiles)=>tiles.map(tile=>[tile.title,tile.lastElementChild.textContent])")) == sorted(map(list,expected))
        expect(page.locator(".is-answer")).to_have_count(0)
        expect(page.locator("#probabilityEvidence")).to_contain_text("每個未知格均為")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        screenshots=os.getenv("LAYOUT_SCREENSHOT_DIR")
        if screenshots and width == 1280:
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=f"{screenshots}/layout-{width}.png",full_page=True)

        page.reload(wait_until="domcontentloaded")
        expect(page.locator(".is-candidate")).to_have_count(5)
        hit=target["top1"]
        page.locator("#actualRow").fill(str(hit["row"]))
        page.locator("#actualCol").fill(str(hit["col"]))
        page.locator("#resolve").click()
        expect(page.locator(".is-answer span")).to_have_text("39")
        expect(page.locator(".is-answer")).to_have_css("background-color","rgb(21, 128, 61)")
        stored=page.request.get(f"{url}/api/v1/layout/runs/{run['run_id']}").json()
        assert stored["result"] == {key:value for key,value in run.items() if key!="run_id"}
        assert stored["outcome"]["actual"] == {"row":hit["row"],"col":hit["col"]}
        page.reload(wait_until="domcontentloaded")
        expect(page.locator(".is-answer span")).to_have_text("39")
        expect(page.locator("#resolve")).to_be_hidden()
        if screenshots and width == 390:
            page.screenshot(path=f"{screenshots}/layout-{width}.png",full_page=True)


def test_8x5_shows_source_and_editable_draft_without_completing():
    url = os.getenv("LAYOUT_BROWSER_URL")
    if not url:
        pytest.skip("requires local server and Chromium")
    import cv2
    from playwright.sync_api import expect, sync_playwright

    _, image = cv2.imencode(".png", grid_image(8,5,perspective=True))
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"))
        page = browser.new_page(viewport={"width":390,"height":960},ignore_https_errors=True)
        page.goto(url+"/",wait_until="domcontentloaded")
        expect(page.locator("#modelStatus")).to_contain_text("模型已安裝")
        page.locator("#rows").fill("8")
        page.locator("#cols").fill("5")
        page.locator("#ocrPromptOptions summary").click()
        page.locator("#ocrPrompt").fill("8×5 草稿瀏覽器測試")
        page.locator("#photo").set_input_files({"name":"8x5.png","mimeType":"image/png","buffer":image.tobytes()})
        page.locator("#recognize").click()
        expect(page.locator("#ocrStatus")).to_contain_text("已保留原始矩陣")
        expect(page.locator("#ocrShape")).to_contain_text("8 列 × 5 欄，40 格")
        expect(page.locator("#ocrShape")).to_contain_text("39 格")
        expect(page.locator("#ocrRawOutput")).to_contain_text("<img src=x")
        assert page.locator("#ocrRawOutput img").count()==0
        expect(page.locator(".board-tile")).to_have_count(40)
        expect(page.get_by_role("button",name="R1C1",exact=True)).to_contain_text("1")
        expect(page.locator("#ocrBar")).not_to_have_attribute("value","100")
        expect(page.locator("#confirmed")).not_to_be_checked()
        page.locator("#confirmed").check()
        page.locator("#target").fill("19")
        page.locator("#predict").click()
        expect(page.locator("#status")).to_contain_text("R2C1")
        page.get_by_role("button",name="R2C1",exact=True).click()
        expect(page.locator("#cellEditor")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
