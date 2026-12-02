"""Offline OCR proposals, always requiring explicit human correction/confirmation."""
from io import BytesIO
import numpy as np


def decode(data):
    import cv2
    from PIL import Image
    with Image.open(BytesIO(data)) as image:
        if image.width*image.height > 16_000_000:
            raise ValueError("Image exceeds 16 megapixels")
        image.verify()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode image")
    return image


def rectify(data, rows, cols, corners=None):
    return rectify_image(decode(data), rows, cols, corners)


def validate_corners(image, corners):
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Provide exactly four grid corners")
    if (points < 0).any() or (points[:, 0] >= image.shape[1]).any() or (points[:, 1] >= image.shape[0]).any():
        raise ValueError("Corners outside image")
    return points


def rectify_image(image, rows, cols, corners=None):
    import cv2
    if corners is None:
        from .vision.grid import detect_grid
        detected,diagnostics=detect_grid(image,rows,cols)
        if detected is None:
            return diagnostics
        corners=detected.tolist()
    points = validate_corners(image, corners)
    # Sort clockwise, starting at top-left; accepts camera perspective.
    center = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:,1]-center[1],points[:,0]-center[0]))]
    points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
    if not cv2.isContourConvex(points.reshape(-1,1,2)) or cv2.contourArea(points)<100:
        raise ValueError("Grid quadrilateral is degenerate")
    width,height = cols*80,rows*80
    # Bound rectification memory for extreme aspect ratios.
    if width*height > 2_560_000:
        raise ValueError("Grid exceeds OCR pixel budget")
    dst = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    warped = cv2.warpPerspective(image, cv2.getPerspectiveTransform(points,dst),(width,height))
    return warped, points.tolist()


def recognize(data, rows=None, cols=None, corners=None, retain=False):
    from .vision.dimensions import infer_dimensions
    from .vision.service import recognize_board

    image = decode(data)
    geometry = {"dimension_confidence": "manual", "geometry_score": None, "alternative_candidates": []}
    if rows is None and cols is None:
        if corners is not None:
            corners = validate_corners(image, corners)
        geometry = infer_dimensions(image, corners)
        if geometry["status"] != "detected":
            return geometry
        rows, cols, corners = geometry["rows"], geometry["cols"], geometry["corners"]
    if rows is None or cols is None or not (1 <= rows <= 100 and 1 <= cols <= 100 and rows*cols <= 400):
        raise ValueError("Invalid dimensions")
    rectified = rectify_image(image, rows, cols, corners)
    if isinstance(rectified, dict):
        return rectified
    warped, points = rectified
    metadata = {k: geometry[k] for k in ("dimension_confidence", "geometry_score", "alternative_candidates")}
    import cv2
    lattice = np.float32([(col, row) for row in range(rows+1) for col in range(cols+1)])
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]), np.float32(points)
    )
    image_lattice = cv2.perspectiveTransform(lattice[None, :, :], transform)[0].tolist()
    return {**recognize_board(data, warped, rows, cols, points, retain=retain),
            **metadata, "total_cells": rows*cols, "image_lattice": image_lattice}
