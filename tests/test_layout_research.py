import itertools

import numpy as np

from taiwan_lottery.api.v1.endpoints.layout_prediction import live_prediction
from taiwan_lottery.ml.layout.live_schema import LivePredictionRequest
from taiwan_lottery.ml.layout.research.features import FEATURES, candidate_features
from taiwan_lottery.ml.layout.research.model import permutation_marginals, summarize


def test_exact_partial_permutation_matches_enumeration():
    a = np.array([[1,3,4],[2,1,1],[5,1,2]])
    expected = np.zeros_like(a, dtype=float)
    for cols in itertools.permutations(range(3)):
        weight = np.prod(a[np.arange(3),cols])
        expected[np.arange(3),cols] += weight
    result = permutation_marginals(a)
    assert np.allclose(result, expected/expected.sum(axis=0)[0])
    assert np.allclose(result.sum(axis=0), 1)
    assert np.allclose(result.sum(axis=1), 1)


def test_experimental_spread_and_uniform_are_preserved():
    board = LivePredictionRequest(rows=2,cols=2,cells=[1,None,None,4],target=2)
    plain = np.full((2,2),.5)
    sharp = np.tile([.9,.1],(2,1))
    flat = summarize(board, {"flat":plain}, [1.])
    trace = summarize(board, {"flat":plain,"sharp":sharp}, [.5,.5])
    assert np.allclose(flat["research_score_matrix"],.5)
    assert .5 < trace["research_top1"]["score"] < .9
    assert trace["research_score_kind"] == "experimental_research_score"
    assert np.array(trace["research_model_matrices"]["sharp"])[0,0] == .9
    assert len(trace["research_ranking"]) == 2


def test_missing_artifact_does_not_change_formal_distribution(monkeypatch):
    board = LivePredictionRequest(rows=8,cols=5,cells=[*range(1,31),*([None]*10)],target=32)
    monkeypatch.setenv("LAYOUT_RESEARCH_MODEL","/missing-layout-research.json")
    result = live_prediction(board, [], [], [])
    assert result["probability_status"] == "uniform_baseline"
    assert result["evidence_level"] == result["alpha"] == 0
    assert np.allclose(result["probability_matrix"],.1)
    assert result["research_evidence_status"] == "experimental_existing_models"


def test_candidate_features_require_only_masked_board_and_requested_number():
    a = candidate_features([1,0,0,4],2,2,2)
    assert a.shape == (2,len(FEATURES))
    assert np.isfinite(a).all()
    assert np.all(a[:,FEATURES.index("parity")]==0)
    assert np.all(a[:,FEATURES.index("magnitude")]==2)


def test_live_research_artifact_does_not_promote_probability(tmp_path, monkeypatch):
    import json

    names = ("cmi", "spatial", "ml")
    position = np.ones((40,40))
    position[30,39] = 6
    artifact = {
        "version":1,"geometry":[8,5,10],"source":"synthetic-test","engine":"synthetic-test",
        "position":position.tolist(),"corpus":[list(range(1,41))],"scales":[1.]*len(FEATURES),
        "coefficients":{name:[0.]*len(FEATURES) for name in names},
        "pool":{"log_pool":[1/7]*7,"stack":[1/7]*7},"benchmark":{},
    }
    path=tmp_path/"research.json"
    path.write_text(json.dumps(artifact))
    monkeypatch.setenv("LAYOUT_RESEARCH_MODEL",str(path))
    board = LivePredictionRequest(rows=8,cols=5,cells=[*range(1,31),*([None]*10)],target=31)
    result = live_prediction(board, [], [], [])
    assert np.allclose(result["probability_matrix"],.1)
    assert result["research_evidence_status"] == "experimental_calc_benchmark"
    assert result["research_top1"]["score"] > .1
    assert len(result["research_ranking_orders"]) == 10
