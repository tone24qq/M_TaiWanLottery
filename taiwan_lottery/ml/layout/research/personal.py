"""Display the locked offline model when its supported geometry is available."""
import json
import logging
import os
from pathlib import Path

import numpy as np
from scipy.special import softmax

from ..assignment import ranking
from .numeric_relations import research_scores

logger = logging.getLogger(__name__)


def personal_research(board):
    artifact = os.getenv("LAYOUT_NUMERIC_RESEARCH_MODEL")
    if (board.rows, board.cols, len(board.unknown)) != (8, 5, 10):
        return {"status": "unsupported_geometry"}
    if not artifact:
        return {"status": "model_unavailable"}
    try:
        model = json.loads(Path(artifact).read_text())
        scored = research_scores(board.cells, board.rows, board.cols, board.target,
                                 model["weights"], np.asarray(model["position"]))
        i = board.missing.index(board.target)
        pool = np.asarray(model["pools"]["log_pool"])
        families = np.stack([matrix[i] for matrix in scored["family"].values()])
        log_pool = pool @ np.log(families)
        combined = softmax(.5 * (log_pool + np.log(scored["global"])))
        if not np.isfinite(combined).all():
            raise ValueError("Non-finite scores")
        components = {}
        for j, cell in enumerate(board.unknown):
            components[cell] = {"whole_board": float(scored["whole"][j]),
                                "numeric_relation": float(scored["numeric_relation_research_score"][i,j]),
                                "remaining_set": float(scored["remaining"][j]),
                                "global_assignment": float(scored["global"][j])}
        order = ranking(board, combined)
        for candidate in order:
            cell = (candidate["row"]-1)*board.cols + candidate["col"]-1
            candidate.update(components[cell])
        return {"status": "ready", "ranking": order}
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        logger.warning("Personal numeric research artifact could not be loaded")
        return {"status": "model_unavailable"}
