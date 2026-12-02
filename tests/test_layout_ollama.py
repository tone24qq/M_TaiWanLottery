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
    return client.post("/api/v1/layout/recognize", files={"file":("board.png",buf.getvalue(),"image/png")}, data={"baseline":"true",**form})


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


def test_compact_stream_and_precise_cell_counts(api, monkeypatch):
    from taiwan_lottery.ml.layout import ollama_stream
    def model(req):
        payload=json.loads(req.content)
        assert payload["stream"] and payload["keep_alive"]=="30m"
        assert payload["format"]["maxItems"]==6
        assert payload["options"]["num_predict"] < 150
        assert len(payload["messages"])==1
        chunks = [dict(message={"content":x}) for x in ("[1,", "2,-", "1,0,0,", "6]")]
        chunks += [dict(done=True,eval_count=30,eval_duration=1_000_000_000)]
        return httpx.Response(200,content="\n".join(map(json.dumps,chunks)))
    install_mock(monkeypatch,model)
    photo=BytesIO()
    Image.new("RGB",(60,60)).save(photo,format="PNG")
    response=api.post("/api/v1/layout/recognize/stream",files={"file":("board.png",photo.getvalue())},
                      data={"rows":2,"cols":3,"long_edge":640})
    events=[json.loads(line) for line in response.text.splitlines()]
    assert [x["completed"] for x in events if x["stage"]=="output"]==[0,1,2,5,6]
    result=events[-1]["result"]
    assert result["cells"] == [1,2,None,None,None,6]
    assert result["review"][0]["col"]==3
    assert result["performance"]["tokens_per_second"]==30
    with pytest.raises(ValueError):
        ollama_stream.parse_board('[1,"2",0]',1,3)
    with pytest.raises(ValueError):
        ollama_stream.parse_board('[1,2]',1,3)


def test_cancelling_stream_releases_inference_and_closes_connection(monkeypatch):
    from taiwan_lottery.ml.layout import ollama_stream

    class PausedModel(httpx.AsyncByteStream):
        def __init__(self):
            self.closed = False

        async def __aiter__(self):
            await asyncio.Event().wait()
            yield b""

        async def aclose(self):
            self.closed = True

    model=PausedModel()
    install_mock(monkeypatch,lambda req:httpx.Response(200,stream=model))
    async def scenario():
        photo=BytesIO()
        Image.new("RGB",(60,60)).save(photo,format="PNG")
        events=ollama_stream.events(photo.getvalue(),2,3,None,640)
        while json.loads(await anext(events))["stage"]!="heartbeat":
            pass
        assert vision._inference.locked()
        await events.aclose()
        assert model.closed and not vision._inference.locked()
    asyncio.run(scenario())


def test_weak_geometry_retains_full_image(monkeypatch):
    import numpy as np
    from taiwan_lottery.ml.layout.vision import board_image

    photo=np.zeros((400,600,3),dtype=np.uint8)
    quad=np.float32([[20,20],[540,20],[540,350],[20,350]])
    monkeypatch.setattr(board_image,"detect_grid",lambda *_:(quad,{"score":.35}))
    *_,meta=board_image.prepare_board(photo,5,8,None,640)
    assert not meta["cropped"]
    assert meta["input_size"]==[600,400]
    *_,meta=board_image.prepare_board(photo,5,8,quad,640)
    assert meta["cropped"]
    assert meta["input_size"][0] < 600


def test_resolution_environment_override(monkeypatch):
    from pydantic import ValidationError
    from taiwan_lottery.config import Settings

    monkeypatch.setenv("OLLAMA_OCR_LONG_EDGE","1280")
    assert Settings().OLLAMA_OCR_LONG_EDGE==1280
    monkeypatch.setenv("OLLAMA_OCR_LONG_EDGE","641")
    with pytest.raises(ValidationError):
        Settings()


def test_original_profile_stays_accessible_through_progress_route(api,monkeypatch):
    def model(req):
        data=json.loads(req.content)
        assert not data["stream"]
        return httpx.Response(200,json={"message":{"content":json.dumps(
            shaped([("UNOPENED",None)]*6))}})
    install_mock(monkeypatch,model)
    photo=BytesIO()
    Image.new("RGB",(60,60)).save(photo,format="PNG")
    result=api.post("/api/v1/layout/recognize/stream",files={"file":("board.png",photo.getvalue())},
                    data={"rows":2,"cols":3,"baseline":"true"})
    events=[json.loads(line) for line in result.text.splitlines() if line]
    assert [x["stage"] for x in events]==["read","model","result"]
    assert events[-1]["result"]["unknown_count"]==6


def test_default_wire_matches_one_shot_cli_and_preserves_original(api,monkeypatch):
    from base64 import b64decode
    from taiwan_lottery.ml.layout.ollama_matrix import matrix_prompt
    from taiwan_lottery.ml.layout import ollama_stream

    photo=BytesIO()
    Image.new("RGB",(60,60)).save(photo,format="PNG")
    def unexpected(*args):
        raise AssertionError("Plain mode should preserve the uploaded bytes")
    monkeypatch.setattr(ollama_stream,"prepare_board",unexpected)
    def model(req):
        assert req.url.path=="/api/generate"
        body=json.loads(req.content)
        assert body["stream"] is True and "format" not in body and "options" not in body
        assert body["prompt"]==matrix_prompt(2,3)
        assert b64decode(body["images"][0])==photo.getvalue()
        chunks=['```json\n[[1,nu','ll,"?', '"], [4,', '5,6]]\n```']
        frames=[{"response":s} for s in chunks]+[{"done":True}]
        return httpx.Response(200,content="\n".join(map(json.dumps,frames)))
    install_mock(monkeypatch,model)
    form={"rows":2,"cols":3}
    files={"file":("board.png",photo.getvalue(),"image/png")}
    url="/api/v1/layout/recognize"
    response=api.post(url+"/stream",files=files,data=form)
    events=[json.loads(line) for line in response.text.splitlines()]
    assert [x["completed"] for x in events if x["stage"]=="output"]==[0,1,2,4,6]
    result=events[-1]["result"]
    assert result["cells"]==[1,None,None,4,5,6]
    assert result["unopened"]==[{"row":1,"col":2}]
    assert result["review"][0]["col"]==3
    assert result["performance"]["profile"]=="plain_original"
    assert api.post(url,files=files,data=form).json()["cells"]==result["cells"]


@pytest.mark.parametrize("text", ['[[1],[2,3]]','[["1",null]]','[[true,null]]','[[1,2]] trailing'])
def test_plain_matrix_rejects_invalid_cells_or_shape(text):
    from taiwan_lottery.ml.layout.ollama_matrix import parse_matrix
    with pytest.raises(ValueError):
        parse_matrix(text)
