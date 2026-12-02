"""Offline fit/validation and runtime adapter for audited workbook recalculations."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from .calibration import (NO_EDGE, Observation, evaluate_distributions, losses,
                          summarize_distributions)
from .models import Association, Position, Similarity, Statistical
from .schema import HistoryRequest, PredictionRequest

MIN_BOARDS = 20


def provenance(workbook, spreadsheet_engine, generated_at, source_engine="Microsoft Excel"):
    """Audit a supplied original file using the existing, strict workbook audit."""
    from .blind.workbook import inspect_workbook

    audit = inspect_workbook(Path(workbook))
    return {
        "manufacturing_source_hash": audit["workbook_sha256"],
        "generator_type": audit["mechanism"], "formula_audit": audit,
        "spreadsheet_engine": spreadsheet_engine, "source_engine": source_engine,
        "engine_mismatch": spreadsheet_engine != source_engine,
        "board_size": audit["logical_reshape"], "generated_at": generated_at,
    }


def fit_models(training):
    return [cls().fit(training) for cls in (Statistical, Position, Association, Similarity)]


def ensemble(board, models):
    return np.mean([model.scores(board) for model in models if model.ready], axis=0)


def _records(entries, models, rows, cols, hidden, seal=None):
    observations = []
    for entry in entries:
        board = PredictionRequest(rows=rows, cols=cols, **entry["prediction"])
        unknown = board.unknown
        if len(unknown) != hidden or board.target not in board.missing:
            raise ValueError("Manufacturing observation disagrees with the frozen board")
        row = tuple(ensemble(board, models)[board.missing.index(board.target)])
        if seal:
            seal(entry["board_fingerprint"], {"prediction": board.model_dump(), "scores": row,
                                              "unknown_positions": unknown})
        actual = entry["revealed_position"]
        if actual not in unknown:
            raise ValueError("Manufacturing outcome is outside the frozen prediction")
        observations.append(Observation(row, unknown.index(actual)))
    return observations


def _fresh_metrics(records, distributions, label):
    rows = []
    for record, probability in zip(records, distributions, strict=True):
        m = len(probability)
        order = np.argsort(-probability, kind="stable")
        rank = int(np.flatnonzero(order == record.actual)[0])+1
        log_loss, brier = losses(probability, record.actual)
        uniform = label == "uniform_baseline"
        top1 = 1/m if uniform else int(rank <= 1)
        rows.append({"top1": top1, "top3": min(3,m)/m if uniform else int(rank <= 3),
                     "top5": min(5,m)/m if uniform else int(rank <= 5),
                     "mrr": sum(1/i for i in range(1,m+1))/m if uniform else 1/rank,
                     "actual_rank": (m+1)/2 if uniform else rank, "log_loss": log_loss, "brier": brier,
                     "top_hit": top1, "top_confidence": float(max(probability)),
                     "baseline_log_loss": float(np.log(m)), "distribution_kind": label})
    return summarize_distributions(rows)


def fit_prior(source, rows, cols, hidden, development, validation, fresh, *, freeze=None):
    """Fit alpha on validation and evaluate exactly that mixture on fresh boards.

    Input comes from the offline audited recalculation pipeline. Each entry
    carries the same provenance key and a unique full-permutation fingerprint.
    Validation and fresh entries contain a public mask frozen before scoring.
    """
    key = source_key(source)
    partition = [*development, *validation, *fresh]
    if any(entry["source_key"] != key for entry in partition):
        raise ValueError("Workbook, formula, mapping or spreadsheet engine mismatch")
    if len({entry["board_fingerprint"] for entry in partition}) != len(partition):
        raise ValueError("Physical manufacturing boards overlap across corpora")
    logical = source["board_size"]
    if (rows, cols) != (logical["rows"], logical["cols"]):
        raise ValueError("Geometry differs from audited workbook mapping")
    training = [HistoryRequest(rows=rows, cols=cols, cells=entry["cells"],
                               source=entry["board_fingerprint"]).cells for entry in development]
    models = fit_models(training)
    val = _records(validation, models, rows, cols, hidden, freeze and freeze.validation)

    def mix(record, alpha):
        return (1-alpha)/hidden + alpha*np.asarray(record.scores)

    alpha = 0.
    report, fresh_metrics = None, None
    if len(training) >= Position.minimum and min(len(val), len(fresh)) >= MIN_BOARDS:
        def objective(weight):
            return np.mean([losses(mix(r, weight), r.actual)[0] for r in val])

        opt = minimize_scalar(objective, bounds=(0, 1), method="bounded")
        candidate = float(opt.x) if opt.success and opt.fun < objective(0) else 0.
        if freeze:
            freeze.policy({"source_key": key, "rows": rows, "cols": cols, "unknown_count": hidden,
                           "alpha": candidate})
        test = _records(fresh, models, rows, cols, hidden, freeze and freeze.fresh)
        report = evaluate_distributions(test, [mix(r, candidate) for r in test])
        if report["confidence_interval"][0] > 0:
            alpha = candidate
        fresh_metrics = {
            "uniform_baseline": _fresh_metrics(test, [mix(r, 0.) for r in test], "uniform_baseline"),
            "ordinary_ensemble": _fresh_metrics(test, [mix(r, 1.) for r in test], "relative_score"),
            "locked_shrunk_ensemble": _fresh_metrics(
                test, [mix(r, candidate) for r in test], "manufacturing_prior"
            ),
        }
    return {
        "schema_version": 1, "source": source, "source_key": key, "rows": rows, "cols": cols,
        "unknown_count": hidden, "development": training, "manufacturing_samples": len(training),
        "validation_samples": len(val), "fresh_samples": len(fresh), "alpha": alpha,
        "alpha_reason": "validated_fresh_log_loss_gain" if alpha else NO_EDGE,
        "evidence_above_uniform": bool(alpha),
        "baseline_metric": report["baseline_log_loss"] if report else None,
        "model_metric": report["calibration_log_loss"] if report else None,
        "confidence_interval": report["confidence_interval"] if report else None,
        "fresh_evaluation": fresh_metrics,
    }


def source_key(source):
    fields = {key: source[key] for key in (
        "manufacturing_source_hash", "formula_audit", "spreadsheet_engine", "board_size", "source_engine"
    )}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def prior_for_board(board, requested_source, artifact_path=None):
    """Use only an explicitly selected, compatible and operator-provisioned prior."""
    path = artifact_path or os.getenv("LAYOUT_MANUFACTURING_PRIOR")
    if not path or not requested_source:
        return None
    artifact = json.loads(Path(path).read_text())
    if (artifact["schema_version"] != 1 or artifact["source_key"] != requested_source
            or source_key(artifact["source"]) != requested_source
            or (artifact["rows"], artifact["cols"], artifact["unknown_count"]) !=
            (board.rows, board.cols, len(board.unknown))):
        return None
    interval = artifact["confidence_interval"]
    alpha = artifact["alpha"] if (artifact["fresh_samples"] >= MIN_BOARDS and interval
                                   and interval[0] > 0 and artifact["evidence_above_uniform"]) else 0.
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid manufacturing alpha")
    matrix = ensemble(board, fit_models(artifact["development"])) if alpha else None
    return {**{k: v for k, v in artifact.items() if k != "development"}, "alpha": alpha, "matrix": matrix}
