"""Bounded OpenCV preprocessing for one whole-board inference."""
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from ..ocr import validate_corners
from .dimensions import infer_dimensions
from .grid import detect_grid, ordered


def decode_board(data):
    with Image.open(BytesIO(data)) as header:
        if header.format not in {"JPEG", "PNG"} or header.width * header.height > 16_000_000:
            raise ValueError("請上傳有效的 JPG 或 PNG，解析度上限為 1600 萬像素。")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("無法解碼照片。")
    return image


def resize_long(image, limit):
    scale = min(1, limit / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def prepare_board(image, rows, cols, corners, long_edge=None):
    started = perf_counter()
    source_size = list(image.shape[1::-1])
    small = resize_long(image, 960)
    # Map across OpenCV's rounded resize dimensions using each axis independently.
    sx, sy = small.shape[1] / image.shape[1], small.shape[0] / image.shape[0]
    points = ordered(validate_corners(image, corners)) if corners is not None else None
    detection = "manual" if rows is not None else "model"
    if rows is None:
        candidates = infer_dimensions(small, points * [sx, sy] if points is not None else None)
        if candidates["status"] == "detected":
            rows, cols = candidates["rows"], candidates["cols"]
            if points is None:
                points = ordered(np.asarray(candidates["corners"]) / [sx, sy])
            detection = "opencv"
    elif points is None:
        quad, geometry = detect_grid(small, rows, cols)
        # Weak quadrilaterals can include printed headers or lose edge cells.
        # Retain the full image in that case; the caller can supply four corners.
        if quad is not None and geometry.get("score", 0) >= .55:
            points = ordered(quad / [sx, sy])
    n = rows * cols if rows is not None else None
    if long_edge is not None:
        limit = long_edge
    elif points is None or n is None or n > 100:
        limit = 1600
    else:
        limit = 960 if n <= 60 else 1280
    if points is not None:
        if not cv2.isContourConvex(points) or cv2.contourArea(points) < 100:
            raise ValueError("盤面四角無法形成有效矩形。")
        sides = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        width, height = float(max(sides[::2])), float(max(sides[1::2]))
        scale = min(1, limit / max(width, height))
        w, h = max(2, round(width*scale)), max(2, round(height*scale))
        destination = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        image = cv2.warpPerspective(image, cv2.getPerspectiveTransform(points, destination), (w, h))
        # Keep a small white margin so the outermost cells remain distinct.
        margin = min(8, max(2, min(w,h)//50))
        image = cv2.copyMakeBorder(image, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255,255,255))
    image = resize_long(image, limit)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("無法編碼盤面。")
    stats = {"source_size": source_size, "input_size": list(image.shape[1::-1]),
             "encoded_bytes": encoded.nbytes, "long_edge": limit, "cropped": points is not None,
             "dimension_source": detection, "prepare_ms": (perf_counter()-started)*1000}
    return encoded, rows, cols, points, stats
