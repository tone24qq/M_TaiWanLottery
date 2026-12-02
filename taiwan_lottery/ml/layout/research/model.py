"""Experimental scores. No dependency on formal calibration or outcomes."""
import json
import logging
import os
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .features import FEATURES, FAMILIES, candidate_features
from ..assignment import ranking

logger = logging.getLogger(__name__)

NAMES = ("position", "permutation", "hamming", "plackett_luce", "cmi", "spatial", "ml")


def permutation_marginals(weights):
    """Exact marginals under a product of weights over bijective assignments."""
    weights = np.asarray(weights, dtype=float)
    m = weights.shape[-1]
    full = (1 << m)-1
    forward = np.zeros((*weights.shape[:-2], full+1))
    backward = np.zeros_like(forward)
    forward[..., 0] = backward[..., full] = 1
    for mask in range(full):
        row = mask.bit_count()
        for col in range(m):
            bit = 1 << col
            if not mask & bit:
                forward[..., mask|bit] += forward[..., mask]*weights[..., row, col]
    out = np.zeros_like(weights)
    for mask in range(full-1, -1, -1):
        row = mask.bit_count()
        for col in range(m):
            bit = 1 << col
            if not mask & bit:
                term = weights[..., row, col]*backward[..., mask|bit]
                backward[..., mask] += term
                out[..., row, col] += forward[..., mask]*term
    return out/forward[..., full, None, None]


def sequential_marginals(weights):
    """PL-style completion, in sorted missing-number order.

    At each step the next number chooses among unoccupied positions using
    its weights. This is a completion policy on the observed subproblem.
    """
    w = np.asarray(weights, dtype=float)
    m = w.shape[-1]
    full = (1 << m)-1
    mass = np.zeros((*w.shape[:-2], full+1))
    mass[...,0] = 1
    out = np.zeros_like(w)
    for mask in range(full):
        row = mask.bit_count()
        allowed = [j for j in range(m) if not mask & (1 << j)]
        available = w[...,row,allowed]
        probs = available/available.sum(axis=-1,keepdims=True)
        for k,j in enumerate(allowed):
            value = mass[...,mask]*probs[...,k]
            out[...,row,j] += value
            mass[...,mask|(1 << j)] += value
    return out


def logits(cells, rows, cols, model):
    missing = sorted(set(range(1, len(cells)+1))-set(cells))
    unknown = np.flatnonzero(np.asarray(cells)==0)
    position = np.asarray(model["position"])[np.ix_(np.asarray(missing)-1, unknown)]
    data = np.stack([candidate_features(cells, rows, cols, number) for number in missing])
    centered = (data-data.mean(axis=1, keepdims=True))/np.asarray(model["scales"])
    prior = np.asarray(model["corpus"])
    visible = np.flatnonzero(np.asarray(cells))
    overlap = (prior[:,visible]==np.asarray(cells)[visible]).sum(axis=1)
    sample_weight = np.exp(.6*overlap)
    local = np.stack([1.+((prior[:,unknown]==number)*sample_weight[:,None]).sum(axis=0)
                      for number in missing])
    return {
        "position": np.log(position),
        "permutation": np.log(permutation_marginals(position)),
        "hamming": np.log(local),
        "plackett_luce": np.log(sequential_marginals(position)),
        **{name: centered @ np.asarray(model["coefficients"][name]) for name in ("cmi", "spatial", "ml")},
    }, centered


def geometric(scores, weights, temperature=1.):
    return softmax(np.sum(weights[..., None]*np.log(np.maximum(scores, 1e-15)), axis=-2)*temperature, axis=-1)


def pairwise_preference(scores):
    """Bradley–Terry comparisons derived from the fitted candidate odds."""
    odds = scores[..., :,None]+scores[...,None,:]
    wins = (scores[..., :,None]/odds).sum(axis=-1)
    return wins/wins.sum(axis=-1,keepdims=True)


def summarize(board, sources, weights, temperature=1., model=None, centered=None, benchmarks=None):
    names = list(sources)
    stack = np.stack(list(sources.values()), axis=-2)
    final = geometric(stack, np.asarray(weights), temperature)
    index = board.missing.index(board.target)
    family = {}
    if model is not None:
        coef = np.asarray(model["coefficients"]["ml"])
        for name, keys in FAMILIES.items():
            ix = [FEATURES.index(key) for key in keys]
            family[name] = softmax(centered[..., ix] @ coef[ix], axis=-1).tolist()
    raw = ranking(board, final[index])
    for candidate in raw:
        col = board.unknown.index((candidate["row"]-1)*board.cols+candidate["col"]-1)
        candidate["signals"] = {
            name: float(np.log(sources[name][index,col]*len(board.unknown)))
            for name in names
        }
    return {
        "research_score_kind": "experimental_research_score",
        "research_score_matrix": final.tolist(),
        "research_ranking": raw,
        "research_ranking_orders": np.argsort(-final,axis=-1,kind="stable").tolist(),
        "research_top1": raw[0], "research_top3": raw[:3], "research_top5": raw[:5],
        "research_entropy": float(-sum(final[index]*np.log(final[index]))),
        "research_signal_sources": names,
        "research_model_weights": dict(zip(names, map(float, weights))),
        "research_temperature": temperature,
        "research_evidence_status": ("experimental_calc_benchmark" if model is not None
                                     else "experimental_existing_models"),
        "research_model_matrices": {name: value.tolist() for name, value in sources.items()},
        "research_feature_family_matrices": family,
        "research_pairwise_preference_matrix": (pairwise_preference(sources["ml"]).tolist()
                                                if "ml" in sources else None),
        "research_arithmetic_matrix": stack.mean(axis=-2).tolist(),
        "research_log_pool_matrix": geometric(stack, np.asarray(weights)).tolist(),
        "research_stacked_matrix": (geometric(stack, np.asarray(model["pool"]["stack"]))
                                    if model else final).tolist(),
        "research_benchmark": benchmarks,
        "research_manufacturing_provenance": (
            {"source_sha256":model["source"],"engine":model["engine"]} if model else None
        ),
    }


def research_output(board, prediction):
    path = os.getenv("LAYOUT_RESEARCH_MODEL")
    if path and (board.rows,board.cols,len(board.unknown)) == (8,5,10):
        try:
            artifact = json.loads(Path(path).read_text())
            if artifact["version"] != 1 or artifact["geometry"] != [8,5,10]:
                raise ValueError("Unsupported research model artifact")
            scores, centered = logits([x or 0 for x in board.cells], board.rows, board.cols, artifact)
            if not all(np.isfinite(x).all() for x in scores.values()):
                raise ValueError("Non-finite research artifact scores")
            pool = artifact["pool"]
            weights = np.asarray(pool["log_pool"])
            if weights.shape != (len(scores),) or not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(),1):
                raise ValueError("Invalid research weights")
            return summarize(board, {k:softmax(v,axis=-1) for k,v in scores.items()},
                             pool["log_pool"], model=artifact, centered=centered,
                             benchmarks=artifact["benchmark"])
        except (OSError, ValueError, TypeError, KeyError, IndexError, FloatingPointError):
            logger.warning("Ignoring unavailable or invalid layout research artifact")
    sources = {r["model"]:np.asarray(r["score_matrix"]) for r in prediction["round1"] if r["status"]=="ready"}
    return summarize(board, sources, np.full(len(sources),1/len(sources)))
