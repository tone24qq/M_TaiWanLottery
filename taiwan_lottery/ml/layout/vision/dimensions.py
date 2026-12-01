"""Infer grid dimensions from two independent rectified line profiles."""
import cv2
import numpy as np

from .grid import grid_score, ordered, repeated_cell_candidates


def _quads(gray):
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 9
    )
    height, width = gray.shape
    minimum = max(12, min(height, width) // 35)
    lines = cv2.bitwise_or(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, minimum), np.uint8)),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((minimum, 1), np.uint8)),
    )
    candidates = []
    for mask in (cv2.Canny(gray, 40, 140), binary, cv2.morphologyEx(
        lines, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
            hull = cv2.convexHull(contour)
            if cv2.contourArea(hull) < max(1500, height * width * .045):
                continue
            for epsilon in (.01, .025):
                quad = cv2.approxPolyDP(hull, epsilon * cv2.arcLength(hull, True), True)
                if len(quad) == 4:
                    points = ordered(quad.reshape(4, 2))
                    if min(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)) >= 18:
                        if not any(np.max(np.linalg.norm(points - p, axis=1)) < 4 for p in candidates):
                            candidates.append(points)
    return candidates


def _periods(profile):
    # Merge double edges of printed rules before testing lattice periods.
    runs = np.flatnonzero(profile >= .35)
    bands = np.split(runs, np.flatnonzero(np.diff(runs) > 4) + 1)
    peaks = np.array([np.average(band, weights=profile[band]) for band in bands if len(band)])
    length = len(profile) - 1
    peaks = peaks[(peaks > 7) & (peaks < length - 7)]
    candidates = []
    for count in range(1, min(100, length // 7) + 1):
        step = length / count
        expected = np.arange(1, count) * step
        if not len(expected) or not len(peaks):
            if not len(expected) and not len(peaks):
                candidates.append((count, .75))
            continue
        distances = abs(peaks[:, None] - expected)
        tolerance = min(step * .23, max(5, step * .12))
        hits = distances.min(axis=0) <= tolerance
        explained = distances.min(axis=1) <= tolerance
        if hits.mean() < .72 or explained.mean() < .72:
            continue
        fit = 1 - .25 * (distances.min(axis=0)[hits] / tolerance).mean()
        candidates.append((count, float(np.sqrt(hits.mean() * explained.mean()) * fit)))
    return candidates


def _contour_centers(binary):
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(contour) for contour in contours if cv2.contourArea(contour) >= 25]
    return np.array(boxes, dtype=float).reshape(-1, 4)


def _cell_coverage(boxes, rows, cols, height, width):
    # Interior cell holes and repeated scratch covers can both corroborate a
    # period inferred from rules. Small character-sized contours are ignored.
    cell_width, cell_height = width / cols, height / rows
    x, y, w, h = boxes.T
    centers = np.column_stack(((x + w/2)/cell_width, (y + h/2)/cell_height))
    slots = np.floor(centers)
    regular = np.max(abs(centers-slots-.5), axis=1) < .22
    sized = ((w >= .5*cell_width) & (w <= 1.05*cell_width) &
             (h >= .5*cell_height) & (h <= 1.05*cell_height))
    return len(np.unique(slots[regular & sized], axis=0))/(rows*cols)


def infer_dimensions(image, corners=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1, 1200 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale < 1 else gray
    quads = [ordered(np.asarray(corners) * scale)] if corners is not None else _quads(small)
    candidates = {}
    for quad in quads:
        if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 100:
            continue
        side = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        width = int(np.clip(max(side[0], side[2]), 100, 1000))
        height = int(np.clip(max(side[1], side[3]), 100, 1000))
        dst = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
        warp = cv2.warpPerspective(small, cv2.getPerspectiveTransform(quad, dst), (width, height))
        binary = cv2.adaptiveThreshold(warp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 31, 9)
        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, max(14, width//4)), np.uint8))
        vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((max(14, height//4), 1), np.uint8))
        boxes = _contour_centers(binary)
        for rows, hs in _periods((horizontal > 0).mean(axis=1)):
            for cols, vs in _periods((vertical > 0).mean(axis=0)):
                if rows * cols > 400 or max(rows, cols) < 3:
                    continue
                # Prefer the full outer frame to similarly scored inset subgrids.
                area = cv2.contourArea(quad) / small.size
                line_score = (.5 * (hs + vs)) * (.75 + .25 * np.sqrt(area))
                coverage = _cell_coverage(boxes, rows, cols, height, width)
                score = .96*line_score + .04*coverage
                key = (rows, cols)
                if key not in candidates or score > candidates[key]["geometry_score"]:
                    candidates[key] = dict(rows=rows, cols=cols, total_cells=rows*cols,
                                           geometry_score=float(score), corners=(quad/scale).tolist())
    if not candidates and corners is None:
        # White or broken rules may lack a closed frame at the original
        # scale. Rectify the repeated covers first, then verify both axes.
        for quad, inliers, _, rows, cols in repeated_cell_candidates(small):
            coverage = inliers / (rows*cols)
            support = grid_score(small, quad, rows, cols)
            if coverage < .50 or support < .60:
                continue
            key = (int(rows), int(cols))
            score = float(.95*support + .05*coverage)
            if key not in candidates or score > candidates[key]["geometry_score"]:
                candidates[key] = dict(rows=key[0], cols=key[1], total_cells=key[0]*key[1],
                                       geometry_score=score, corners=(ordered(quad)/scale).tolist())
    ranked = sorted(candidates.values(), key=lambda item: -item["geometry_score"])
    best = ranked[0] if ranked else None
    margin = best["geometry_score"] - ranked[1]["geometry_score"] if len(ranked) > 1 else 1
    if not best or best["geometry_score"] < .68 or margin < .045:
        return {"status": "needs_dimension_confirmation", "dimension_confidence": "low",
                "geometry_score": best["geometry_score"] if best else None,
                "reason": "competing_or_insufficient_grid_geometry", "alternative_candidates": ranked[:5]}
    return {**best, "status": "detected", "dimension_confidence": "high",
            "alternative_candidates": ranked[1:6]}
