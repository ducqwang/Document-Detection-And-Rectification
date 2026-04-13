"""
Method A – Contour-based document boundary detection.

Pipeline:
    1. Dilate edge map to connect broken edges.
    2. Find all external contours.
    3. Filter by area (min/max ratio of image area).
    4. Approximate each contour to a polygon (approxPolyDP).
    5. Return the largest 4-sided polygon as the document boundary.

If no valid quadrilateral is found, returns None for 'corners'.
"""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _dilate_edges(edges: np.ndarray, iterations: int = 2) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.dilate(edges, kernel, iterations=iterations)


def _find_quad_contours(edges: np.ndarray, image_area: int,
                        min_ratio: float, max_ratio: float,
                        epsilon_frac: float) -> list:
    """
    Find all contours that approximate to a 4-sided polygon with valid area.

    Returns list of (area, approx_contour) sorted by area descending.
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_ratio * image_area or area > max_ratio * image_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon_frac * peri, True)
        if len(approx) == 4:
            quads.append((area, approx))
    quads.sort(key=lambda x: x[0], reverse=True)
    return quads


def detect_boundary_contour(edges: np.ndarray, image: np.ndarray, cfg: dict) -> dict:
    """
    Method A: Canny edges → dilate → find largest quadrilateral contour.

    Args:
        edges:  Binary edge map from edge_detection module.
        image:  Original BGR image (for size reference and debug overlay).
        cfg:    boundary section of config dict.

    Returns:
        dict with keys:
            'corners'     – np.ndarray shape (4,2) float32 [TL,TR,BR,BL], or None
            'all_quads'   – list of candidate quadrilateral contours (for debug)
            'success'     – bool
            'timing_ms'   – float
    """
    t0 = time.perf_counter()

    h, w = image.shape[:2]
    image_area = h * w

    dilate_iter = cfg.get("dilate_iterations", 2)
    dilated = _dilate_edges(edges, iterations=dilate_iter)

    min_ratio = cfg.get("min_area_ratio", 0.10)
    max_ratio = cfg.get("max_area_ratio", 0.98)
    epsilon_frac = cfg.get("approx_epsilon", 0.02)

    quads = _find_quad_contours(dilated, image_area, min_ratio, max_ratio, epsilon_frac)

    corners = None
    if quads:
        best_approx = quads[0][1]  # largest area quadrilateral
        corners = best_approx.reshape(4, 2).astype(np.float32)
        logger.debug("Contour method: found %d quad candidates, best area=%.0f",
                     len(quads), quads[0][0])
    else:
        logger.warning("Contour method: no valid quadrilateral found")

    elapsed_ms = (time.perf_counter() - t0) * 1000

    return {
        "corners": corners,
        "all_quads": [q[1] for q in quads],
        "success": corners is not None,
        "timing_ms": elapsed_ms,
    }
