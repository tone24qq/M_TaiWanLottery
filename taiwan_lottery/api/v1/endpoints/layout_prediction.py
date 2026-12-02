"""Local layout workflow using the existing async SQLAlchemy session."""
from datetime import datetime, timezone
import hashlib
import json
from threading import Lock
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from taiwan_lottery.api.deps import get_db
from taiwan_lottery.db.models.layout import LayoutHistory, LayoutRun
from taiwan_lottery.ml.layout.schema import PredictionRequest, HistoryRequest, Resolution
from taiwan_lottery.ml.layout.live_schema import LivePredictionRequest, EvidenceEvaluationRequest
from taiwan_lottery.ml.layout.registry import CLASSES
from taiwan_lottery.ml.layout.predictor import predict
from taiwan_lottery.ml.layout.assignment import ranking
from taiwan_lottery.ml.layout.research.model import research_output
from taiwan_lottery.ml.layout.research.personal import personal_research
from taiwan_lottery.ml.layout.calibration import Observation, probability_evidence
from taiwan_lottery.ml.layout.manufacturing_prior import prior_for_board
from taiwan_lottery.ml.layout.backtesting import metrics
from taiwan_lottery.ml.layout.evidence_evaluation import evaluate_evidence
from taiwan_lottery.config import settings
from taiwan_lottery.ml.layout import ollama_vision, ollama_stream

router = APIRouter()
# Serialize CPU training/RNG scopes inside each application process.
_compute_lock = Lock()
PROBABILITY_POLICY_VERSION = "layout-probability-v1"


def compute(fn, *args):
    with _compute_lock:
        return fn(*args)


async def corpus(db, rows, cols):
    found = (await db.scalars(select(LayoutHistory).where(
        LayoutHistory.rows==rows, LayoutHistory.cols==cols).order_by(LayoutHistory.id))).all()
    if len(found)>200:
        raise HTTPException(422,"Interactive budget is 200 same-size layouts; use offline training for larger corpora")
    return found


async def prior_evaluation(db, rows, cols, history_ids):
    records = (await db.scalars(select(LayoutRun).where(
        LayoutRun.kind=="evaluation",LayoutRun.rows==rows,LayoutRun.cols==cols
    ).order_by(LayoutRun.id.desc()))).all()
    # Reuse only an evaluation based on exactly the current corpus, never future/different data.
    for record in records:
        if record.request.get("history_ids")==history_ids:
            return record.result.get("votes",[])
    return []


@router.get("/models")
async def models(rows: int=10, cols: int=10, db: AsyncSession=Depends(get_db)):
    if not 1<=rows*cols<=400 or not 1<=rows<=100 or not 1<=cols<=100:
        raise HTTPException(422,"Invalid dimensions")
    history = await corpus(db,rows,cols)
    result = []
    for cls in CLASSES:
        import importlib.util
        available = not cls.package or importlib.util.find_spec(cls.package) is not None
        ready = available and len(history)>=cls.minimum
        result.append({"model":cls.name,"status":"ready" if ready else "not_ready",
                       "reason":None if ready else ("insufficient_complete_layouts" if available else "dependency_unavailable"),
                       "minimum_complete_layouts":cls.minimum,"available_complete_layouts":len(history)})
    return result


@router.post("/history")
async def add_history(body: HistoryRequest, db: AsyncSession=Depends(get_db)):
    fingerprint = hashlib.sha256(json.dumps([body.rows,body.cols,body.cells]).encode()).hexdigest()
    record = LayoutHistory(rows=body.rows,cols=body.cols,cells=body.cells,
                           source=body.source,fingerprint=fingerprint)
    db.add(record)
    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(409,"Duplicate source or complete layout")
    return {"id":record.id,"status":"confirmed"}


async def real_observations(db, board):
    if not board.physical_board_id:
        return []
    # Select the first forecast for each physical board before filtering by
    # reveal fraction or outcome. Its later re-uploads cannot become holdouts.
    first_runs = select(
        LayoutRun.id,
        func.row_number().over(partition_by=LayoutRun.physical_board_id,
                               order_by=(LayoutRun.frozen_at, LayoutRun.id)).label("board_order"),
    ).where(
        LayoutRun.kind == "prediction",
        LayoutRun.physical_board_id.is_not(None),
        LayoutRun.physical_board_id != board.physical_board_id,
    ).subquery()
    rows = (await db.execute(select(
        LayoutRun.result["calibration_input"],
        LayoutRun.outcome["actual"],
        LayoutRun.frozen_at,
        LayoutRun.resolved_at,
    ).join(first_runs, first_runs.c.id == LayoutRun.id).where(
        first_runs.c.board_order == 1,
        LayoutRun.resolved_at.is_not(None),
        LayoutRun.rows == board.rows, LayoutRun.cols == board.cols,
        LayoutRun.request["manufacturing_source_key"].as_string() == board.manufacturing_source_key,
        LayoutRun.result["probability_policy_version"].as_string() == PROBABILITY_POLICY_VERSION,
        LayoutRun.request["personal_test"].as_boolean().is_not(True),
        LayoutRun.request["unknown_count"].as_integer() == len(board.unknown),
    ).order_by(LayoutRun.frozen_at.desc(), LayoutRun.id.desc()).limit(500))).all()
    return [Observation(tuple(inputs["scores"]), inputs["positions"].index(actual), frozen, resolved)
            for inputs, actual, frozen, resolved in reversed(rows)]


def live_prediction(board, history, votes, observations):
    result = predict(board, history, votes, votes)
    if result["status"] == "ready":
        manufacturing = prior_for_board(board, board.manufacturing_source_key)
        result.update(probability_evidence(result["consensus"]["score_matrix"], observations, manufacturing))
        target_index = board.missing.index(board.target)
        target_row = result["probability_matrix"][target_index]
        probabilities = {(cell["row"], cell["col"]): p for cell, p in zip(result["cell_order"], target_row)}
        for candidate in result["consensus"]["ranking"]:
            candidate["probability"] = probabilities[candidate["row"], candidate["col"]]
        status = result["probability_status"]
        if status == "calibrated_estimate" or result["alpha"] > 0:
            raw_scores = {(c["row"], c["col"]): c["score"] for c in result["consensus"]["ranking"]}
            target_ranking = [
                {**c, "probability": c["score"], "score": raw_scores[c["row"], c["col"]]}
                for c in ranking(board, target_row)
            ]
        else:
            target_ranking = result["consensus"]["ranking"]
        top = target_ranking[0]
        assigned = result["consensus"]["target_assignment"]
        result["target_prediction"] = {
            "top1": top, "top3": target_ranking[:3], "top5": target_ranking[:5],
            "ranking_basis": "validated_distribution" if status == "calibrated_estimate" or result["alpha"] > 0
            else "relative_score",
            "assignment_disagrees_with_top1": (assigned["row"], assigned["col"]) != (top["row"], top["col"]),
        }
        result["probability_policy_version"] = PROBABILITY_POLICY_VERSION
        result["calibration_input"] = {"scores": result["raw_score_matrix"][target_index],
                                       "positions": result["cell_order"]}
        result.update(research_output(board, result))
        if getattr(board, "personal_test", False):
            result["personal_research"] = personal_research(board)
        result["board_summary"] = {"rows": board.rows, "cols": board.cols, "total_cells": len(board.cells),
                                   "opened": len(board.cells)-len(board.unknown), "unknown": len(board.unknown)}
    return result


@router.post("/predict")
@router.post("/discuss")
async def discussion(body: LivePredictionRequest, db: AsyncSession=Depends(get_db)):
    frozen_at = datetime.now(timezone.utc)
    history = await corpus(db,body.rows,body.cols)
    visible = [(i, value) for i, value in enumerate(body.cells) if value is not None]
    # A known matching complete board could disclose the current answer
    # even when the client omitted or changed its physical-board identifier.
    history = [h for h in history if h.source != body.physical_board_id
               and not (visible and all(h.cells[i] == value for i, value in visible))]
    ids = [h.id for h in history]
    votes = await prior_evaluation(db,body.rows,body.cols,ids)
    observations = [r for r in await real_observations(db, body) if r.resolved_at < frozen_at]
    result = await run_in_threadpool(compute,live_prediction,body,[h.cells for h in history],votes,observations)
    record = LayoutRun(kind="prediction",rows=body.rows,cols=body.cols, physical_board_id=body.physical_board_id,
        frozen_at=frozen_at, request={**body.model_dump(),"history_ids":ids,"unknown_count":len(body.unknown)},result=result)
    db.add(record)
    await db.flush()
    return {"run_id":record.id,**result}


@router.post("/evaluation")
async def run_evaluation(body: EvidenceEvaluationRequest, db: AsyncSession=Depends(get_db)):
    history = await corpus(db,body.rows,body.cols)
    if body.rows*body.cols>400:
        raise HTTPException(422,"At most 400 cells")
    result = await run_in_threadpool(compute,evaluate_evidence,[h.cells for h in history],
        body.rows,body.cols,body.seed,body.revealed_fraction,body.max_folds,
        lambda board: prior_for_board(board, body.manufacturing_source_key))
    record = LayoutRun(kind="evaluation",rows=body.rows,cols=body.cols,
        request={**body.model_dump(),"history_ids":[h.id for h in history]},result=result)
    db.add(record)
    await db.flush()
    return {"run_id":record.id,**result}


@router.get("/evaluation")
async def latest_evaluation(rows: int=10, cols: int=10, db: AsyncSession=Depends(get_db)):
    record = await db.scalar(select(LayoutRun).where(LayoutRun.kind=="evaluation",
        LayoutRun.rows==rows,LayoutRun.cols==cols).order_by(LayoutRun.id.desc()).limit(1))
    return {"status":"not_ready","reason":"no_walk_forward_evaluation"} if record is None else {
        "run_id":record.id, "request":record.request, **record.result}


@router.get("/runs/{run_id}")
async def get_run(run_id: int, db: AsyncSession=Depends(get_db)):
    record = await db.get(LayoutRun,run_id)
    if record is None:
        raise HTTPException(404,"Run not found")
    return {"run_id":record.id,"request":record.request,"result":record.result,"outcome":record.outcome}


@router.post("/runs/{run_id}/resolve")
async def resolve(run_id: int, body: Resolution, db: AsyncSession=Depends(get_db)):
    record = await db.scalar(select(LayoutRun).where(LayoutRun.id==run_id).with_for_update())
    if record is None or record.kind!="prediction" or record.result.get("status")!="ready":
        raise HTTPException(404,"Unresolved prediction not found")
    if record.outcome is not None:
        raise HTTPException(409,"Outcome already recorded; original prediction cannot be rewritten")
    b = PredictionRequest(**{k:v for k,v in record.request.items() if k!="history_ids"})
    position = (body.row-1)*b.cols + body.col-1
    if body.row>b.rows or body.col>b.cols or position not in b.unknown:
        raise HTTPException(422,"Actual target must be in a previously hidden cell")
    actual = (body.row,body.col)
    outcomes = []
    for review in record.result["round2"]:
        before = metrics(review["before_ranking"],actual)
        after = metrics(review["after_ranking"],actual)
        outcomes.append({"model":review["model"],"before":before,"after":after,
                         "revision_result":after["mrr"]-before["mrr"],
                         "hit":bool(after["top1"])})
    record.outcome = {"actual":body.model_dump(),"votes":outcomes,
        "consensus":metrics(record.result["consensus"]["ranking"],actual)}
    result = record.result
    if result.get("probability_matrix") and result.get("number_order"):
        target = result["number_order"].index(b.target)
        exported = list(zip(result["cell_order"], result["probability_matrix"][target]))
        formal = sorted(exported, key=lambda x: -x[1])
        actual_p = next(p for cell,p in formal if (cell["row"],cell["col"]) == actual)
        assigned = result["consensus"].get("target_assignment") or {}
        record.outcome["formal"] = {
            "probability": actual_p, "probability_status": result.get("probability_status"),
            "evidence_level": result.get("evidence_level"),
            "tied_cells": sum(p == actual_p for _,p in formal),
            "ranking": (metrics([cell for cell,_ in formal],actual)
                        if result.get("probability_status") != "uniform_baseline" else None),
            "hungarian_hit": (assigned.get("row"),assigned.get("col")) == actual,
        }
    research = (result.get("personal_research") or {}).get("ranking") or result.get("research_ranking")
    if research:
        record.outcome["research"] = metrics(research,actual)
    record.resolved_at = datetime.now(timezone.utc)
    return record.outcome


@router.get("/recognize/status")
async def recognition_status():
    if settings.LAYOUT_OCR_BACKEND == "legacy":
        return {"backend": "legacy", "model": "legacy OCR"}
    return await ollama_vision.model_status()


@router.post("/recognize/inspect")
async def inspect_draft(body: ollama_vision.Draft):
    result = ollama_vision.inspect_board(body)
    if body.target is not None and not result["review"]:
        if body.target not in result["remaining_numbers"]:
            raise HTTPException(422, "目標必須是盤面範圍內的剩餘數字。")
    return result


@router.post("/recognize")
async def image_recognition(file: UploadFile=File(...), rows: int | None=Form(None),
                            cols: int | None=Form(None), corners: str | None=Form(None), retain: bool=Form(False),
                            baseline: bool=Form(False), prompt: str | None=Form(None, max_length=4000)):
    if (rows is not None or cols is not None) and (
        rows is None or cols is None or not (1 <= rows <= 100 and 1 <= cols <= 100 and rows*cols <= 400)
    ):
        raise HTTPException(422,"Invalid dimensions")
    data = await file.read(8*1024*1024+1)
    if len(data)>8*1024*1024:
        raise HTTPException(413,"Image exceeds 8 MiB")
    if settings.LAYOUT_OCR_BACKEND == "ollama":
        async def discard_progress(_event):
            pass
        try:
            if baseline:
                return await ollama_vision.recognize(data, rows, cols)
            return await ollama_stream.run(data,rows,cols,json.loads(corners) if corners else None,
                                           None,discard_progress,prompt)
        except ollama_vision.VisionError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422,"盤面四角格式不正確。") from exc
    from taiwan_lottery.ml.layout.ocr import recognize
    try:
        points = json.loads(corners) if corners else None
        return await run_in_threadpool(compute,recognize,data,rows,cols,points,retain)
    except (ValueError,TypeError,RuntimeError,OSError) as exc:
        raise HTTPException(422,str(exc))


@router.get("/recognize/processor")
async def ocr_processor():
    if settings.LAYOUT_OCR_BACKEND != "ollama":
        return {"mode":"legacy OCR"}
    return await ollama_stream.report_processor()


@router.post("/recognize/warmup")
async def ocr_warmup():
    if settings.LAYOUT_OCR_BACKEND != "ollama":
        raise HTTPException(409,"預熱只適用於 Ollama 模式。")
    try:
        return await ollama_stream.warmup()
    except ollama_vision.VisionError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@router.post("/recognize/stream")
async def stream_recognition(file: UploadFile=File(...), rows: int | None=Form(None),
                             cols: int | None=Form(None), corners: str | None=Form(None),
                             long_edge: int | None=Form(None), baseline: bool=Form(False), prompt: str | None=Form(None, max_length=4000)):
    if settings.LAYOUT_OCR_BACKEND != "ollama":
        raise HTTPException(409,"串流辨識只適用於 Ollama 模式。")
    if (rows is not None or cols is not None) and (
        rows is None or cols is None or not (1 <= rows <= 100 and 1 <= cols <= 100 and rows*cols <= 400)
    ):
        raise HTTPException(422,"尺寸不正確，最多 400 格。")
    if long_edge not in (None,640,960,1280,1600):
        raise HTTPException(422,"長邊必須為 640、960、1280 或 1600。")
    try:
        points = json.loads(corners) if corners is not None else None
    except ValueError as exc:
        raise HTTPException(422,"盤面四角格式不正確。") from exc
    data = await file.read(8*1024*1024+1)
    if len(data)>8*1024*1024:
        raise HTTPException(413,"照片超過 8 MiB。")
    return StreamingResponse(ollama_stream.events(data, rows, cols, points,
                             long_edge, baseline=baseline, prompt_override=prompt),
                             media_type="application/x-ndjson",
                             headers={"Cache-Control":"no-store","X-Accel-Buffering":"no"})
