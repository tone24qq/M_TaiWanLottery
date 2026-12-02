import asyncio
import json
import os

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()
MODEL = "qwen3-vl:4b-instruct"


@app.get("/api/tags")
def tags():
    return {"models":[{"name":MODEL}]}


@app.get("/api/ps")
def processor():
    return {"models":[{"name":MODEL,"size":1000,"size_vram":0}]}


@app.post("/api/chat")
def chat(body:dict):
    assert body["model"] == MODEL
    if not body["messages"]:
        return {"done":True}
    assert body["messages"][0]["images"][0]
    values = [-1,*range(2,31),*([0]*10)]
    if not body["stream"]:
        cells = [{"state":"UNCERTAIN" if i==-1 else "OPENED" if i else "UNOPENED",
                  "value":i if i>0 else None} for i in values]
        return {"message":{"content":json.dumps(dict(rows=5,cols=8,cells=cells))}}
    content = values if body["format"].get("type")=="array" else {"r":5,"c":8,"v":values}
    async def chunks():
        if delay := float(os.getenv("OLLAMA_MOCK_DELAY","0")):
            await asyncio.sleep(delay)
        raw=json.dumps(content)
        for i in range(0,len(raw),14):
            yield json.dumps({"message":{"content":raw[i:i+14]},"done":False})+"\n"
            if delay:
                await asyncio.sleep(delay/10)
        yield json.dumps({"done":True,"eval_count":80,"eval_duration":500_000_000,"load_duration":1})+"\n"
    return StreamingResponse(chunks(),media_type="application/x-ndjson")


@app.post("/api/generate")
def generate(body:dict):
    assert body["model"]==MODEL and body["images"] and "format" not in body
    matrix=[["?" if i==1 else i if i<=30 else None for i in range(r,r+8)]
            for r in range(1,41,8)]
    if body["prompt"] == "8×5 草稿瀏覽器測試":
        matrix = [[None]*5 for _ in range(8)]
        matrix[0][0] = "01"
        matrix[1] = ["<img src=x onerror=alert(1)>", None, None, None]
    async def chunks():
        delay=float(os.getenv("OLLAMA_MOCK_DELAY","0"))
        if delay:
            await asyncio.sleep(delay)
        raw=json.dumps(matrix)
        for i in range(0,len(raw),14):
            yield json.dumps({"response":raw[i:i+14],"done":False})+"\n"
            if delay:
                await asyncio.sleep(delay/10)
        yield json.dumps({"done":True,"eval_count":80,"eval_duration":500_000_000})+"\n"
    return StreamingResponse(chunks(),media_type="application/x-ndjson")
