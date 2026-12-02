"""Compact Qwen transcription and cancellable Ollama NDJSON decoding."""
import asyncio
from base64 import b64encode
from contextlib import suppress
from functools import lru_cache
import json
import logging
import re
from time import perf_counter

import cv2
import httpx
import numpy as np
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, RootModel

from taiwan_lottery.config import settings
from .ollama_vision import Cell, Dimension, Transcription, VisionError, _inference, inspect_board
from . import ollama_vision
from .ollama_matrix import MatrixCounter, inspect_matrix, matrix_prompt
from .vision.board_image import decode_board, prepare_board


logger = logging.getLogger(__name__)
METRICS = ("load_duration", "prompt_eval_count", "prompt_eval_duration",
           "eval_count", "eval_duration", "total_duration")


class CompactBoard(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    r: Dimension
    c: Dimension
    v: list[int] = Field(max_length=400)


@lru_cache(maxsize=400)
def array_schema(n):
    return {"type": "array", "minItems": n, "maxItems": n, "items": {"type": "integer"}}


def parse_board(value, rows, cols):
    if rows is None:
        result = CompactBoard.model_validate_json(value)
        rows, cols, values = result.r, result.c, result.v
    else:
        values = RootModel[list[int]].model_validate_json(value, strict=True).root
    if rows * cols != len(values) or len(values) > 400:
        raise ValueError("Invalid matrix size")
    cells = [Cell.model_construct(state="UNOPENED" if x == 0 else "UNCERTAIN" if x == -1 else "OPENED",
                                  value=None if x in (0, -1) else x) for x in values]
    return Transcription.model_construct(rows=rows, cols=cols, cells=cells)


class CellCounter:
    """Consume each complete integer once; a token split across chunks stays pending."""
    integer = re.compile(r"\s*-?\d+\s*([,\]])")

    def __init__(self):
        self.buffer = ""
        self.started = False
        self.done = False
        self.count = 0

    def feed(self, text):
        if self.done:
            return
        if not self.started:
            _, bracket, text = text.partition("[")
            if not bracket:
                return
            self.started = True
        self.buffer += text
        while match := self.integer.match(self.buffer):
            self.count += 1
            self.buffer = self.buffer[match.end():]
            if match[1] == "]":
                self.done = True
                return


def options(n):
    return {**{key: val for key, val in {"num_ctx":settings.OLLAMA_NUM_CTX,
        "num_batch":settings.OLLAMA_NUM_BATCH,"num_thread":settings.OLLAMA_NUM_THREAD,
        "num_gpu":settings.OLLAMA_NUM_GPU}.items() if val is not None},
        "temperature": 0, "num_predict": 4 * (n or 400) + 64}


async def report_processor():
    try:
        async with ollama_vision.client() as connection:
            status = await ollama_vision.request(connection, "GET", "/api/ps", timeout=2)
        for model in status.get("models", []):
            if settings.OLLAMA_MODEL in (model.get("name"), model.get("model")):
                size, vram = model.get("size", 0), model.get("size_vram", 0)
                if size > 0:
                    mode = "CPU" if vram == 0 else "GPU" if vram >= size else "CPU + GPU"
                    return {"mode":mode,"model_bytes":size,"vram_bytes":vram,
                            "context_length":model.get("context_length")}
    except (VisionError, AttributeError, TypeError):
        pass
    return {"mode": "未知／模型尚未載入"}


async def warmup():
    if _inference.locked():
        raise VisionError(409, "已有辨識工作執行中。")
    async with _inference, ollama_vision.client() as connection:
        await ollama_vision.request(connection, "POST", "/api/chat", json={
            "model": settings.OLLAMA_MODEL, "messages": [], "stream": False, "keep_alive": "30m",
            "options": {k:v for k,v in options(1).items() if k not in ("temperature","num_predict")}})
    return {"status": "ready", "processor": await report_processor()}


async def run(data, rows, cols, corners, long_edge, emit, prompt_override=None):
    if _inference.locked():
        raise VisionError(409, "已有辨識工作執行中，請等候完成後重試。")
    start = perf_counter()
    async with _inference:
        await emit({"stage":"read"})
        compact = long_edge is not None
        points = None
        try:
            if compact:
                image = await run_in_threadpool(decode_board, data)
                read_ms = (perf_counter()-start)*1000
                await emit({"stage":"prepare"})
                encoded, rows, cols, points, stats = await run_in_threadpool(
                    prepare_board, image, rows, cols, corners, long_edge)
                del image
            else:
                await run_in_threadpool(ollama_vision.verify_image, data)
                read_ms = (perf_counter()-start)*1000
                encoded = data
                stats = {"prepare_ms":0,"encoded_bytes":len(data),"cropped":False,
                         "dimension_source":"manual" if rows else "model","profile":"plain_original"}
        except (ValueError, TypeError, OSError, cv2.error, Image.DecompressionBombError) as exc:
            raise VisionError(422, "無法讀取照片或校正盤面。請檢查格式、解析度或四角。") from exc
        n = rows * cols if rows is not None else None
        await emit({"stage":"dimensions","rows":rows,"cols":cols,"total":n})
        await emit({"stage":"model","total":n})
        payload = {"model":settings.OLLAMA_MODEL,"stream":True,"keep_alive":"30m"}
        if compact:
            initial = ("Output ONLY a JSON array with exactly %d integers, %d rows × %d columns. " % (n, rows, cols)
                       if n else 'Output ONLY {"r":rows,"c":columns,"v":[integers]}. ')
            prompt = (initial + "Original board row-major, top-left first. Each cell: visible integer, 0 covered, -1 unclear. "
                      "Use compact JSON. Never infer, fill, reorder or deduplicate. Ignore labels outside the grid.")
            payload.update(options=options(n),format=array_schema(n) if n else CompactBoard.model_json_schema())
            counter = CellCounter()
        else:
            prompt = (prompt_override or "").strip() or matrix_prompt(rows,cols)
            counter = MatrixCounter()
        images = [b64encode(encoded).decode("ascii")]
        if compact:
            path = "/api/chat"
            payload["messages"] = [{"role":"user","content":prompt,"images":images}]
        else:
            path = "/api/generate"
            payload.update(prompt=prompt,images=images)
        del encoded
        chunks = []
        request_at = perf_counter()
        first = None
        total_chars = 0
        header = ""
        output_total = n
        final = None
        stream_issue = None
        try:
            async with asyncio.timeout(settings.OLLAMA_TIMEOUT_SECONDS):
                async with ollama_vision.client() as connection:
                    async with connection.stream("POST",path,json=payload) as response:
                        if response.status_code == 404:
                            raise VisionError(503,f"Ollama 找不到 {settings.OLLAMA_MODEL}，請以 ollama list 檢查。")
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.strip():
                                continue
                            record = json.loads(line)
                            if not isinstance(record, dict) or record.get("error"):
                                raise ValueError("Unexpected stream frame")
                            content = record.get("message",{}).get("content","") if compact else record.get("response","")
                            if content:
                                if first is None:
                                    first = perf_counter()
                                    await emit({"stage":"output","completed":0,"total":n})
                                total_chars += len(content)
                                if total_chars > 24_000:
                                    raise ValueError("Invalid response length")
                                chunks.append(content)
                                if compact and output_total is None and len(header) < 256 and not counter.started:
                                    header += content
                                    prefix = header.split("[",1)[0]
                                    axes = [re.search(r'"'+axis+r'"\s*:\s*(\d+)\s*,',prefix) for axis in ("r","c")]
                                    if all(axes):
                                        inferred = [int(m[1]) for m in axes]
                                        if all(1 <= d <= 100 for d in inferred) and inferred[0]*inferred[1] <= 400:
                                            output_total = inferred[0]*inferred[1]
                                previous = counter.count
                                counter.feed(content)
                                if counter.count != previous:
                                    await emit({"stage":"output","completed":counter.count,"total":output_total,
                                                "output_seconds":perf_counter()-first})
                            if record.get("done") is True:
                                final = record
                                break
            if final is None:
                raise ValueError("Incomplete stream")
        except (TimeoutError, httpx.TimeoutException) as exc:
            stream_issue = "Ollama 回應逾時。請檢查 Ollama 配置或延長逾時。"
            if compact or not chunks:
                raise VisionError(504,stream_issue) from exc
        except httpx.ConnectError as exc:
            raise VisionError(503,"無法連線本機 Ollama。請啟動 Ollama 後重試。") from exc
        except (ValueError, AttributeError, httpx.HTTPError) as exc:
            stream_issue = "Ollama 串流未完整輸出盤面。"
            if compact or not chunks:
                raise VisionError(502,stream_issue) from exc
        await emit({"stage":"validate","total":n})
        validation_at = perf_counter()
        final = final or {}
        raw = "".join(chunks)
        diagnostics = None
        if compact:
            try:
                result = parse_board(raw,rows,cols)
            except (ValueError, TypeError) as exc:
                raise VisionError(502,"盤面格式或格數不符。請確認列欄及照片後重試。") from exc
        else:
            inspected = inspect_matrix(raw,rows,cols)
            diagnostics = inspected.diagnostics
            result = inspected.board
            if stream_issue:
                diagnostics["issues"].insert(0,stream_issue)
            elif final.get("done_reason") == "length" and diagnostics["issues"]:
                diagnostics["issues"].insert(0,"Ollama 已達輸出上限。")
        status = "invalid_output" if result is None else "needs_confirmation"
        board = inspect_board(result) if result is not None else {}
        if diagnostics is not None and result is not None:
            if diagnostics["issues"]:
                status = "needs_correction"
            for proposal in board["proposals"]:
                if (proposal["row"],proposal["col"]) in inspected.unresolved_positions:
                    proposal["correction_reason"] = "原始輸出無法可靠對應此格，請對照原圖填寫。"
            diagnostics["review"] = board["review"]
        perf = {"read_ms":read_ms, **stats, "runner_options":payload.get("options",{}), "validation_ms":(perf_counter()-validation_at)*1000,
                "first_token_ms":(first-request_at)*1000 if first is not None else None,
                **{k:final.get(k) for k in METRICS}}
        perf["tokens_per_second"] = perf["eval_count"]*1e9/perf["eval_duration"] if (
            perf["eval_count"] and perf["eval_duration"]) else None
        elapsed = (perf_counter()-start)*1000
        perf.update(whole_board_ms=elapsed, per_cell_ms=elapsed/len(result.cells) if result else None, rss_bytes=None)
        outcome = {**board,"status":status,"backend":"ollama","model":settings.OLLAMA_MODEL,
                   "rows":result.rows if result else rows,"cols":result.cols if result else cols,
                   "performance":perf,"engines":[],"capture_id":None}
        if diagnostics is not None:
            outcome["diagnostics"] = diagnostics
        if points is not None and result is not None:
            rr,cc=np.indices((result.rows+1,result.cols+1),dtype=np.float32)
            lattice=np.stack((cc,rr),axis=-1).reshape(1,-1,2)
            src=np.float32([[0,0],[result.cols,0],[result.cols,result.rows],[0,result.rows]])
            outcome["image_lattice"]=cv2.perspectiveTransform(lattice,cv2.getPerspectiveTransform(src,points))[0].tolist()
        await emit({"stage":"result","result":outcome})
        return outcome


async def events(data, rows, cols, corners, long_edge, baseline=False, prompt_override=None):
    """Heartbeat detects disconnect even while Ollama is still loading."""
    queue = asyncio.Queue(maxsize=8)

    async def produce():
        try:
            if baseline:
                await queue.put({"stage":"read"})
                await queue.put({"stage":"model"})
                result = await ollama_vision.recognize(data,rows,cols)
                await queue.put({"stage":"result","result":result})
            else:
                await run(data,rows,cols,corners,long_edge,queue.put,prompt_override)
        except VisionError as exc:
            await queue.put({"stage":"error","status":exc.status,"detail":str(exc)})
        except Exception:
            logger.exception("Unexpected OCR pipeline error")
            await queue.put({"stage":"error","status":500,"detail":"辨識失敗，請查看伺服器紀錄。"})

    task = asyncio.create_task(produce())
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=1)
            except TimeoutError:
                event = {"stage":"heartbeat"}
            yield json.dumps(event,ensure_ascii=False) + "\n"
            if event["stage"] in ("error","result"):
                return
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
