"""Probability evaluation on frozen predictions, independently of assignment."""
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import t

MIN_FIT = 20
MIN_VALIDATION = 20
EPSILON = 1e-12
NO_EDGE = "No evidence of predictive advantage over uniform baseline."


@dataclass(frozen=True)
class Observation:
    scores: tuple[float, ...]
    actual: int
    frozen_at: datetime | None = None
    resolved_at: datetime | None = None


def temperature_scale(scores, temperature):
    # Existing consensus produces nonnegative row-normalized scores, not logits.
    return softmax(np.log(np.maximum(scores, EPSILON)) / temperature, axis=-1)


def losses(probabilities, actual):
    row = np.asarray(probabilities, dtype=float)
    return -float(np.log(max(EPSILON, row[actual]))), float(row @ row - 2*row[actual] + 1)


def confidence_interval(gains):
    gains = np.asarray(gains)
    mean = float(gains.mean())
    if len(gains) < 2:
        return None
    radius = float(t.ppf(.975, len(gains)-1) * gains.std(ddof=1) / np.sqrt(len(gains)))
    return [mean-radius, mean+radius]


def evaluate_distributions(records, distributions):
    observed = [losses(p, r.actual) for r, p in zip(records, distributions, strict=True)]
    baseline = [losses(np.full(len(r.scores), 1/len(r.scores)), r.actual) for r in records]
    loss, brier = np.mean(observed, axis=0)
    baseline_loss, baseline_brier = np.mean(baseline, axis=0)
    gains = np.asarray(baseline)[:, 0] - np.asarray(observed)[:, 0]
    # One observation per independent physical board.
    return {
        "calibration_log_loss": float(loss), "calibration_brier": float(brier),
        "baseline_log_loss": float(baseline_loss), "baseline_brier": float(baseline_brier),
        "confidence_interval": confidence_interval(gains),
        "relative_log_loss_improvement": float((baseline_loss-loss)/baseline_loss) if baseline_loss else 0.,
    }


def fit_temperature(records):
    """Fit the prefix and require improvement on an independent chronological block."""
    if len(records) < MIN_FIT + MIN_VALIDATION:
        return None
    # Fixed holdout size. Additional chronological observations grow the fitting prefix.
    fit, holdout = records[:-MIN_VALIDATION], records[-MIN_VALIDATION:]
    first_freeze = holdout[0].frozen_at
    if first_freeze is not None:
        fit = [r for r in fit if r.resolved_at is not None and r.resolved_at < first_freeze]
    if len(fit) < MIN_FIT:
        return None
    if all(np.ptp(r.scores) < EPSILON for r in fit):
        return None

    def objective(log_temperature):
        return np.mean([losses(temperature_scale(r.scores, np.exp(log_temperature)), r.actual)[0]
                        for r in fit])

    opt = minimize_scalar(objective, bounds=(-4, 6), method="bounded")
    if not opt.success:
        return None
    temperature = float(np.exp(opt.x))
    report = evaluate_distributions(holdout, [temperature_scale(r.scores, temperature) for r in holdout])
    return {"temperature": temperature, **report, "fit_samples": len(fit),
            "validation_samples": len(holdout),
            "evidence_above_uniform": report["confidence_interval"][0] > 0}


def probability_evidence(matrix, records=(), manufacturing=None):
    """Layer on the unchanged score matrix and its Hungarian objective."""
    scores = np.asarray(matrix, dtype=float)
    m = scores.shape[1]
    uniform = np.full_like(scores, 1/m)
    count = len(records)
    report = fit_temperature(records)
    accepted = report is not None and report["evidence_above_uniform"]
    prior = manufacturing
    alpha = prior["alpha"] if prior else 0.
    # Half-life is MIN_FIT additional real boards. Effective manufacturing
    # weight decreases continuously even while real calibration is unqualified.
    prior_weight = alpha * MIN_FIT / (MIN_FIT + count)
    probabilities = uniform.copy()
    if prior_weight:
        probabilities += prior_weight * (prior["matrix"] - uniform)
    if accepted:
        real_weight = count / (MIN_FIT + count)
        probabilities += real_weight * (temperature_scale(scores, report["temperature"]) - uniform)
    status = ("calibrated_estimate" if accepted else "manufacturing_prior" if prior
              else "uniform_baseline" if np.allclose(scores, uniform) else "uncalibrated_score")
    level = 3 if accepted else 2 if prior and count else 1 if prior else 0
    source = ("real_oos_and_manufacturing" if accepted and prior_weight else "real_oos" if accepted
              else "manufacturing_and_limited_real_oos" if prior and count
              else "manufacturing_prior" if prior else "uniform_baseline")
    metadata = {key: report.get(key) if report else None for key in (
        "calibration_log_loss", "calibration_brier", "baseline_log_loss", "baseline_brier",
        "temperature", "fit_samples", "validation_samples", "confidence_interval",
    )}
    return {
        **metadata, "raw_score_matrix": scores.tolist(), "baseline_probability_matrix": uniform.tolist(),
        "probability_matrix": probabilities.tolist(), "probability_status": status,
        "evidence_level": level, "evidence_source": source, "real_oos_samples": count,
        "calibration_samples": count if report else 0,
        "calibration_method": "multiclass_temperature_log_normalized_score" if report else None,
        "manufacturing_samples": prior["manufacturing_samples"] if prior else 0,
        "fresh_samples": prior["fresh_samples"] if prior else 0,
        "alpha": prior_weight, "manufacturing_alpha": alpha,
        "alpha_reason": prior["alpha_reason"] if prior else "no_compatible_manufacturing_evidence",
        "manufacturing_evidence": {k: v for k, v in prior.items() if k != "matrix"} if prior else None,
        "evidence_above_uniform": bool(accepted or prior_weight),
        "probability_reason": ("independent_chronological_validation" if accepted else
                               "real_oos_insufficient_or_no_validated_improvement"),
    }


def distribution_metrics(ranking, actual, *, kind):
    scores = np.asarray([candidate["score"] for candidate in ranking])
    scores = scores / scores.sum() if scores.sum() else np.full(len(scores), 1/len(scores))
    index = next(i for i, cell in enumerate(ranking) if (cell["row"], cell["col"]) == actual)
    log_loss, brier = losses(scores, index)
    return {"log_loss": log_loss, "brier": brier, "top_confidence": float(scores.max()),
            "top_hit": int(index == 0), "distribution_kind": kind}


def summarize_distributions(records):
    if not records:
        return {"status": "not_ready", "samples": 0}
    metrics = {}
    for key in ("top1", "top3", "top5", "mrr", "actual_rank", "log_loss", "brier"):
        metrics["mean_rank" if key == "actual_rank" else key] = float(np.mean([r[key] for r in records]))
    baseline = float(np.mean([r["baseline_log_loss"] for r in records]))
    gains = [r["baseline_log_loss"]-r["log_loss"] for r in records]
    interval = confidence_interval(gains)
    bins = []
    for i in range(10):
        sample = [r for r in records if min(9, int(r["top_confidence"]*10)) == i]
        if sample:
            bins.append({"lower": i/10, "upper": (i+1)/10, "count": len(sample),
                         "mean_score": float(np.mean([r["top_confidence"] for r in sample])),
                         "observed_top1": float(np.mean([r["top_hit"] for r in sample]))})
    return {"status": "scored", "samples": len(records), **metrics, "baseline_log_loss": baseline,
            "relative_log_loss_improvement": (baseline-metrics["log_loss"])/baseline if baseline else 0.,
            "log_loss_gain_ci": interval, "reliability_bins": bins,
            "distribution_kind": records[0]["distribution_kind"],
            "assessment": "Positive held-out log-loss gain" if len(records) >= MIN_VALIDATION
            and interval and interval[0] > 0 else NO_EDGE}
