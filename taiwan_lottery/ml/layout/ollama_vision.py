"""Single-model board transcription. This module has no prediction dependencies."""

import asyncio
from base64 import b64encode
import numpy as np
from io import BytesIO
from ipaddress import ip_address
import json
from time import perf_counter
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from taiwan_lottery.config import settings

Dimension = Annotated[int, Field(ge=1, le=100)]
State = Literal["OPENED", "UNOPENED", "UNCERTAIN"]
_inference = asyncio.Lock()


class Cell(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    state: State
    value: int | None


class Transcription(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    rows: Dimension
    cols: Dimension
    cells: list[Cell] = Field(max_length=400)

    @model_validator(mode="after")
    def rectangular(self):
        if len(self.cells) != self.rows * self.cols:
            raise ValueError("格子總數必須等於列數 × 欄數，且最多 400 格")
        return self


class Draft(Transcription):
    target: int | None = None


class VisionError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status


def inspect_board(board):
    n = len(board.cells)
    states = np.asarray([c.state for c in board.cells])
    raw = [c.value for c in board.cells]
    present = np.fromiter((x is not None for x in raw), dtype=bool, count=n)
    # Use an out-of-range sentinel before NumPy conversion, including oversized JSON integers.
    values = np.fromiter((0 if x is None else x if 1 <= x <= n else -1 for x in raw),
                         dtype=np.int16, count=n)
    open_mask = states == "OPENED"
    hidden_mask = (states == "UNOPENED") & ~present
    valid = open_mask & (values > 0)
    histogram = np.bincount(values[valid], minlength=n+1)
    duplicate = valid & (histogram[values.clip(min=0)] > 1)
    accepted = valid & ~duplicate
    reasons = np.select(
        [(states == "UNCERTAIN") | (open_mask & ~present),
         (states == "UNOPENED") & present, open_mask & (values < 0), duplicate],
        ["需要確認數字或開格狀態","未開格必須為空",f"數字必須在 1–{n}","已開數字重複"],
        default="")
    rr, cc = np.divmod(np.arange(n),board.cols)
    proposals, review, hidden = [], [], []
    for r,c,cell,reason in zip(rr.tolist(),cc.tolist(),board.cells,reasons.tolist()):
        point = {"row":r+1,"col":c+1}
        if reason:
            review.append({**point,"reason":reason})
        elif cell.state == "UNOPENED":
            hidden.append(point)
        proposals.append({**point,"state":cell.state,"value":cell.value,"disputed":bool(reason),
                          "correction_reason":reason or None,"confidence":None,"raw_engines":[],
                          "corrected":False})
    opened = values[accepted].tolist()
    remaining = (np.flatnonzero(histogram[1:]==0)+1).tolist() if not review else None
    return {"opened_numbers":opened,"unopened":hidden,"review":review,
            "opened_count":len(opened),"unknown_count":int(hidden_mask.sum()),"remaining_numbers":remaining,
            "masked_fraction":float(hidden_mask.mean()),"proposals":proposals,
            "cells":[x if ok else None for x,ok in zip(raw,accepted.tolist())]}


def client():
    try:
        address = urlsplit(settings.OLLAMA_BASE_URL)
        if address.port == 0:
            raise ValueError("Invalid port")
        local = address.hostname == "localhost" or ip_address(address.hostname or "").is_loopback
    except ValueError as exc:
        raise VisionError(503, "OLLAMA_BASE_URL 必須是有效的本機 HTTP 位址。") from exc
    if (not local or address.scheme != "http" or address.username or address.password
            or address.path not in ("", "/") or address.query or address.fragment):
        raise VisionError(503, "OLLAMA_BASE_URL 必須指向後端同一台電腦的 HTTP loopback 位址。")
    return httpx.AsyncClient(base_url=settings.OLLAMA_BASE_URL, trust_env=False,
                             timeout=httpx.Timeout(settings.OLLAMA_TIMEOUT_SECONDS, connect=3))


async def request(connection, method, path, **kwargs):
    try:
        response = await connection.request(method, path, **kwargs)
        if response.status_code == 404 and path == "/api/chat":
            raise VisionError(503, f"Ollama 找不到 {settings.OLLAMA_MODEL}。請以 ollama list 確認名稱。")
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError("Expected an object")
        return result
    except httpx.ConnectError as exc:
        raise VisionError(503, "無法連線本機 Ollama。請在同一台電腦啟動 Ollama，再重試。") from exc
    except httpx.TimeoutException as exc:
        raise VisionError(504, "Ollama 回應逾時。請稍後重試，或調整 OLLAMA_TIMEOUT_SECONDS。") from exc
    except (ValueError, httpx.HTTPError) as exc:
        raise VisionError(502, "本機 Ollama 回應異常。請檢查 Ollama 狀態及模型設定。") from exc


async def model_status():
    state = {"model": settings.OLLAMA_MODEL, "connected": False, "installed": None,
             "busy": _inference.locked(), "backend": "ollama"}
    try:
        async with client() as connection:
            tags = await request(connection, "GET", "/api/tags", timeout=3)
        models = tags.get("models")
        if not isinstance(models, list):
            raise VisionError(502, "無法讀取 Ollama 安裝模型清單。")
        installed = any(isinstance(item, dict) and settings.OLLAMA_MODEL in
                        (item.get("name"), item.get("model")) for item in models)
        return {**state, "connected": True, "installed": installed, "detail":
                None if installed else "指定模型未安裝。請以 ollama list 核對 OLLAMA_MODEL。"}
    except VisionError as exc:
        return {**state, "detail": str(exc)}


def verify_image(data):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"} or image.width * image.height > 16_000_000:
                raise ValueError("unsupported image")
            image.verify()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise VisionError(422, "請上傳有效的 JPG 或 PNG，解析度上限為 1600 萬像素。") from exc


async def recognize(data, rows, cols):
    if _inference.locked():
        raise VisionError(409, "已有辨識工作執行中，請等候完成後重試。")
    async with _inference:
        started = perf_counter()
        await run_in_threadpool(verify_image, data)
        schema = Transcription.model_json_schema()
        dimensions = "自行辨識盤面列欄。" if rows is None else f"盤面固定 {rows} 列、{cols} 欄。"
        prompt = (dimensions + "依原始位置由上往下、每列由左往右，逐格輸出。"
                  "只回傳符合 schema 的 JSON。已開且可讀為 OPENED，value 使用整數。"
                  "未開為 UNOPENED，value 使用 JSON null。已開但模糊或無法判斷狀態，使用 UNCERTAIN 與 JSON null。"
                  "禁止猜測、重新排列、補齊數字、使用字串數字或字串 null、因唯一性修正數字。"
                  "只做辨識，不計算剩餘數字、座標清單、機率或預測。\n" + json.dumps(schema))
        async with client() as connection:
            response = await request(connection, "POST", "/api/chat", json={
                "model": settings.OLLAMA_MODEL, "stream": False, "format": schema,
                "options": {"temperature": 0, "num_predict": 8192},
                "messages": [{"role": "user", "content": prompt, "images": [b64encode(data).decode("ascii")]}],
            })
        try:
            if response.get("done_reason") == "length":
                raise ValueError("Incomplete response")
            result = Transcription.model_validate_json(response["message"]["content"])
            if rows is not None and (result.rows, result.cols) != (rows, cols):
                raise ValueError("Dimensions differ")
        except (KeyError, TypeError, ValueError) as exc:
            raise VisionError(502, "辨識回應不完整、格式錯誤或尺寸不符。請指定尺寸後重試，或手動建立盤面。") from exc
        elapsed = (perf_counter() - started) * 1000
        return {**inspect_board(result), "status": "needs_confirmation", "backend": "ollama",
                "rows": result.rows, "cols": result.cols, "model": settings.OLLAMA_MODEL,
                "performance": {"whole_board_ms": elapsed, "per_cell_ms": elapsed/len(result.cells),
                                "rss_bytes": None, **{k:response.get(k) for k in ("load_duration","prompt_eval_count",
                                     "prompt_eval_duration","eval_count","eval_duration","total_duration")}},
                "engines": [], "capture_id": None}
