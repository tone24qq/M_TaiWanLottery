import asyncio
from io import BytesIO
import json

import httpx
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from taiwan_lottery.config import settings
from taiwan_lottery.main import app
from taiwan_lottery.ml.layout import ollama_vision as vision


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(settings, "LAYOUT_OCR_BACKEND", "ollama")
    return TestClient(app)


def upload(client, **form):
    buf = BytesIO()
    Image.new("RGB", (48, 48)).save(buf, format="PNG")
    return client.post("/api/v1/layout/recognize", files={"file":("board.png",buf.getvalue(),"image/png")}, data=form)


def install_mock(monkeypatch, handler):
    monkeypatch.setattr(vision,"client",lambda: httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",transport=httpx.MockTransport(handler)))


def shaped(values):
    return {"rows":2,"cols":3,"cells":[{"state":state,"value":n} for state,n in values]}


def test_connectivity_and_missing_model(api,monkeypatch):
    def offline(request):
        raise httpx.ConnectError("offline",request=request)
    install_mock(monkeypatch, offline)
    base="/api/v1/layout/recognize/status"
    assert api.get(base).json()["connected"] is False
    assert upload(api).status_code == 503
    install_mock(monkeypatch, lambda r: httpx.Response(200,json={"models":[]}) if r.method=="GET"
                 else httpx.Response(404,json={"error":"model missing"}))
    status=api.get(base).json()
    assert status["connected"] and status["installed"] is False
    assert settings.OLLAMA_MODEL in upload(api).json()["detail"]


def test_structured_vision_and_board_validation(api,monkeypatch):
    detected=shaped([("OPENED",1),("OPENED",1),("OPENED",7),("UNCERTAIN",None),
                     ("UNOPENED",None),("OPENED",2)])
    def ollama(req):
        if req.method=="GET":
            return httpx.Response(200,json={"models":[{"name":settings.OLLAMA_MODEL}]})
        assert req.url.path=="/api/chat"
        data=json.loads(req.content)
        assert data["stream"] is False and data["options"]["temperature"] == 0
        assert data["format"]["properties"]["cells"]["type"]=="array"
        assert data["messages"][0]["images"][0].startswith("iVBOR")
        return httpx.Response(200,json={"message":{"content":json.dumps(detected)}})
    install_mock(monkeypatch,ollama)
    from taiwan_lottery.api.v1.endpoints import layout_ocr
    from taiwan_lottery.ml.layout.vision import registry
    def unexpected():
        raise AssertionError("Legacy OCR loaded in Ollama mode")
    monkeypatch.setattr(registry,"engines",unexpected)
    monkeypatch.setattr(layout_ocr,"engines",unexpected)
    assert api.get("/api/v1/layout/ocr/models").json()[0]["installed"]
    assert api.post("/api/v1/layout/ocr/benchmark").status_code == 409
    response=upload(api,rows=2,cols=3)
    assert response.status_code==200,response.text
    data=response.json()
    assert data["cells"] == [None,None,None,None,None,2]
    assert data["unopened"] == [{"row":2,"col":2}]
    assert data["remaining_numbers"] is None and len(data["review"])==4
    assert data["proposals"][2]["value"] == 7
    assert upload(api,rows=3,cols=2).status_code==502
    assert upload(api,rows=2).status_code==422
    detected["cells"][0]["value"]="1"
    assert upload(api).status_code==502
    detected["cells"][0]["value"]=1
    detected["cells"].pop()
    assert upload(api).status_code==502


def test_confirmed_draft_computes_remaining_and_checks_target(api):
    draft=shaped([("OPENED",1),("OPENED",2),("OPENED",3),("UNOPENED",None),
                  ("UNOPENED",None),("OPENED",6)])
    url="/api/v1/layout/recognize/inspect"
    response=api.post(url,json={**draft,"target":4})
    assert response.status_code==200
    result=response.json()
    assert result["opened_numbers"]==[1,2,3,6]
    assert result["remaining_numbers"]==[4,5]
    assert result["masked_fraction"]==pytest.approx(1/3)
    assert api.post(url,json={**draft,"target":2}).status_code==422


def test_inference_is_serial_and_status_remains_available(monkeypatch):
    async def exercise():
        started,release=asyncio.Event(),asyncio.Event()
        async def mock(req):
            if req.method=="GET":
                return httpx.Response(200,json={"models":[]})
            started.set()
            await release.wait()
            return httpx.Response(200,json={"message":{"content":json.dumps(
                {"rows":1,"cols":1,"cells":[{"state":"UNOPENED","value":None}]})}})
        install_mock(monkeypatch,mock)
        buf=BytesIO()
        Image.new("RGB",(5,5)).save(buf,format="JPEG")
        first=asyncio.create_task(vision.recognize(buf.getvalue(),None,None))
        await started.wait()
        try:
            assert (await vision.model_status())["busy"]
            with pytest.raises(vision.VisionError,match="已有辨識工作"):
                await vision.recognize(buf.getvalue(),None,None)
        finally:
            release.set()
            await first
    asyncio.run(exercise())
