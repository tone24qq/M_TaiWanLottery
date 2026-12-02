"""Extend existing walk-forward rankings with independently scored distributions."""
from .assignment import ranking
from .backtesting import evaluate, metrics
from .calibration import Observation, distribution_metrics, probability_evidence, summarize_distributions
from .schema import PredictionRequest


def evaluate_evidence(history, rows, cols, seed, fraction, folds, manufacturing):
    report = evaluate(history, rows, cols, seed, fraction, folds)
    observations, methods = [], {}
    for fold in report["folds"]:
        trace = fold["trace"]
        truth = history[fold["heldout_index"]]
        hidden = {(p["row"], p["col"]) for p in trace["cell_order"]}
        cells = [None if (i//cols+1, i%cols+1) in hidden else value for i, value in enumerate(truth)]
        board = PredictionRequest(rows=rows, cols=cols, cells=cells, target=fold["target"])
        raw = trace["consensus"]["score_matrix"]
        prior = manufacturing(board)
        calibrated = probability_evidence(raw, observations, prior)
        target = board.missing.index(board.target)
        actual = fold["actual"]
        baseline = calibrated["baseline_probability_matrix"][target]
        baseline_rank = ranking(board, baseline)
        baseline_metrics = distribution_metrics(baseline_rank, actual, kind="uniform_baseline")
        expected = metrics(baseline_rank, actual)
        expected.update(top1=baseline[0], top3=min(3, len(baseline))*baseline[0],
                        top5=min(5, len(baseline))*baseline[0], mrr=expected["random_mrr"],
                        actual_rank=(len(baseline)+1)/2, top_hit=baseline[0])
        methods.setdefault("uniform_baseline", []).append({
            **baseline_metrics, **expected, "baseline_log_loss": baseline_metrics["log_loss"]})
        candidates = {name: (method, "relative_score") for name, method in [
            ("ordinary_ensemble", trace["ordinary_ensemble"]),
            ("current_consensus", trace["consensus"]["ranking"]),
            *((p["model"], p["ranking"]) for p in trace["round1"] if p["status"] == "ready"),
        ]}
        if prior:
            manufacturing_only = probability_evidence(raw, manufacturing=prior)
            candidates["manufacturing_shrunk"] = (
                ranking(board, manufacturing_only["probability_matrix"][target]), "manufacturing_prior")
        if calibrated["probability_status"] == "calibrated_estimate":
            candidates["real_calibrated"] = (
                ranking(board, calibrated["probability_matrix"][target]), "calibrated_estimate")
        for name, (ranked, kind) in candidates.items():
            methods.setdefault(name, []).append({
                **metrics(ranked, actual), **distribution_metrics(ranked, actual, kind=kind),
                "baseline_log_loss": baseline_metrics["log_loss"],
            })
        observations.append(Observation(tuple(raw[target]), trace["cell_order"].index(
            {"row": actual[0], "col": actual[1]}
        )))
    report["probability_evaluation"] = {name: summarize_distributions(records) for name, records in methods.items()}
    return report
