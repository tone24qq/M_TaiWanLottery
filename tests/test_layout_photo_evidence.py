from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from taiwan_lottery.api.v1.endpoints.layout_prediction import live_prediction
from taiwan_lottery.ml.layout.calibration import Observation, probability_evidence
from taiwan_lottery.ml.layout.live_schema import LivePredictionRequest
from taiwan_lottery.ml.layout.vision.dimensions import infer_dimensions


def grid_image(rows, cols, perspective=False):
    height, width = rows*42+1, cols*42+1
    sheet = np.full((height, width, 3), 245, np.uint8)
    for row in range(rows):
        for col in range(cols):
            if (row+col) % 3 == 0:
                cv2.rectangle(sheet, (col*42+5, row*42+5), (col*42+37, row*42+37), (95, 95, 95), -1)
    for y in range(0, height, 42):
        cv2.line(sheet, (0,y), (width-1,y), (15,15,15), 2)
    for x in range(0, width, 42):
        cv2.line(sheet, (x,0), (x,height-1), (15,15,15), 2)
    source = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    quad = source + (np.float32([[42,30],[24,65],[46,44],[63,25]]) if perspective else 40)
    photo = cv2.warpPerspective(sheet, cv2.getPerspectiveTransform(source, quad.astype(np.float32)),
                                (width+110, height+110), borderValue=(175, 175, 175))
    cv2.line(photo, (5,height+85), (width+95,height+76), (25,25,25), 3)
    cv2.rectangle(photo, (8,9), (26,24), (25,25,25), 2)
    return photo


@pytest.mark.parametrize("rows,cols", [(4,5), (5,8), (6,10), (8,10), (10,10), (10,12), (10,16), (7,9)])
@pytest.mark.parametrize("perspective", [True, False])
def test_auto_dimensions(rows, cols, perspective):
    result = infer_dimensions(grid_image(rows, cols, perspective))
    assert result["status"] == "detected", result
    assert (result["rows"], result["cols"]) == (rows, cols)


def test_auto_dimensions_declines_no_lattice():
    photo = np.full((340, 400, 3), 240, np.uint8)
    cv2.rectangle(photo, (25,25), (350,290), (10,10,10), 3)
    assert infer_dimensions(photo)["status"] == "needs_dimension_confirmation"


def test_dynamic_matrix_baseline_and_distinct_assignment(monkeypatch):
    board = LivePredictionRequest(rows=5, cols=8, cells=[*range(1,31), *([None]*10)], target=32)
    result = live_prediction(board, [], [], [])
    assert result["number_order"] == list(range(31,41))
    assert np.shape(result["raw_score_matrix"]) == (10,10)
    assert np.allclose(result["probability_matrix"], .1)
    assert len({(x["row"], x["col"]) for x in result["consensus"]["assignment"]}) == 10
    assert result["consensus"]["assignment_disagrees_with_top1"]
    assert result["evidence_level"] == 0


def test_probability_requires_independent_chronological_labels():
    scores = [[.75,.25],[.25,.75]]
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    early = [Observation((.75,.25), 0, start+timedelta(days=i), start+timedelta(days=i+1)) for i in range(41)]
    late = [Observation(r.scores, r.actual, r.frozen_at, start+timedelta(days=50)) for r in early]
    assert probability_evidence(scores, early[:12])["probability_status"] == "uncalibrated_score"
    assert probability_evidence(scores, late)["probability_status"] == "uncalibrated_score"
    unsupported = [Observation((.75,.25), i % 2) for i in range(40)]
    assert np.allclose(probability_evidence(scores, unsupported)["probability_matrix"], .5)
    result = probability_evidence(scores, early)
    assert result["probability_status"] == "calibrated_estimate"
    assert np.allclose(np.sum(result["probability_matrix"], axis=1), 1)
    assert result["calibration_log_loss"] < result["baseline_log_loss"]


def test_manufacturing_isolation_engine_mismatch_and_uniform_fallback(tmp_path, monkeypatch):
    import json
    from taiwan_lottery.ml.layout.blind import workbook
    from taiwan_lottery.ml.layout.manufacturing_prior import fit_prior, prior_for_board, provenance, source_key

    audit = {"workbook_sha256": "original", "mechanism": "RAND_RANK", "logical_reshape": {"rows": 2, "cols": 2}}
    monkeypatch.setattr(workbook, "inspect_workbook", lambda _: audit)
    source = provenance(tmp_path/"test.xlsx", "LibreOffice", "2026-12-01T00:00:00Z")
    assert source["engine_mismatch"]
    key = source_key(source)
    training = [{"source_key": key, "board_fingerprint": "a", "cells": [1,2,3,4]}]
    with pytest.raises(ValueError, match="overlap"):
        fit_prior(source, 2, 2, 2, training, [], training)
    with pytest.raises(ValueError, match="mismatch"):
        fit_prior({**source, "spreadsheet_engine": "Microsoft Excel"}, 2, 2, 2, training, [], [])
    artifact = fit_prior(source, 2, 2, 2, training, [], [])
    assert artifact["alpha"] == 0
    path = tmp_path/"prior.json"
    path.write_text(json.dumps(artifact))
    board = LivePredictionRequest(rows=2, cols=2, cells=[1,2,None,None], target=4)
    assert prior_for_board(board, source_key({**source, "manufacturing_source_hash": "other"}), path) is None
    prior = prior_for_board(board, key, path)
    evidence = probability_evidence([[.8,.2],[.2,.8]], manufacturing=prior)
    assert evidence["evidence_level"] == 1
    assert evidence["probability_status"] == "manufacturing_prior"
    assert np.allclose(evidence["probability_matrix"], .5)
    assert evidence["alpha"] == 0


@pytest.mark.parametrize("rows,cols,m", [(10,10,50),(10,16,80),(7,9,23)])
def test_dynamic_shape_and_probability_rows(rows, cols, m):
    n = rows*cols
    board = LivePredictionRequest(rows=rows, cols=cols, cells=[*range(1,n-m+1), *([None]*m)], target=n)
    result = live_prediction(board, [], [], [])
    assert np.shape(result["raw_score_matrix"]) == (m,m)
    assert np.allclose(np.sum(result["probability_matrix"], axis=1), 1)
    assert np.allclose(result["probability_matrix"], 1/m)


def test_competing_grid_dimensions_require_confirmation():
    first, second = grid_image(8, 10), grid_image(10, 8)
    height = max(first.shape[0], second.shape[0])
    width = first.shape[1]+second.shape[1]+12
    photo = np.full((height, width, 3), 175, np.uint8)
    photo[:first.shape[0], :first.shape[1]] = first
    photo[:second.shape[0], -second.shape[1]:] = second
    result = infer_dimensions(photo)
    assert result["status"] == "needs_dimension_confirmation"
    assert {(8,10),(10,8)} <= {(r["rows"], r["cols"]) for r in result["alternative_candidates"]}


@pytest.mark.parametrize("rows,cols", [(5,8), (8,5)])
def test_repeated_covers_recover_grid_without_closed_frame(monkeypatch, rows, cols):
    from taiwan_lottery.ml.layout.vision import dimensions

    size, offset = 64, 30
    photo = np.full((rows*size+2*offset, cols*size+2*offset, 3), 160, np.uint8)
    white = (245, 245, 245)
    for row in range(rows+1):
        y = offset+row*size
        cv2.line(photo, (offset,y), (offset+cols*size,y), white, 2)
    for col in range(cols+1):
        x = offset+col*size
        cv2.line(photo, (x,offset), (x,offset+rows*size), white, 2)
    for row in range(rows):
        for col in range(cols):
            cv2.circle(photo, (offset+col*size+size//2, offset+row*size+size//2),
                       24, (15,15,15), -1)
    monkeypatch.setattr(dimensions, "_quads", lambda _: [])
    result = dimensions.infer_dimensions(photo)
    assert result["status"] == "detected", result
    assert (result["rows"], result["cols"]) == (rows, cols)
