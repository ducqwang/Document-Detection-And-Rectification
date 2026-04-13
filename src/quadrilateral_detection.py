"""
Method B – Hough line-based quadrilateral detection.

Pipeline:
    1. HoughLinesP on the edge map.
    2. Classify lines as horizontal-ish or vertical-ish.
    3. Cluster near-parallel lines → pick the two extreme horizontal lines
       (top/bottom) and two extreme vertical lines (left/right).
    4. Compute 4 intersection points → document corners.

Falls back gracefully: if fewer than 2 lines of any orientation, returns None.
"""

import itertools
import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _angle_deg(x1, y1, x2, y2) -> float:
    """Angle of line segment in degrees [-90, 90]."""
    return np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))


def _line_to_abc(x1, y1, x2, y2) -> tuple[float, float, float]:
    """Convert two-point line to ax + by + c = 0 form."""
    a = float(y2 - y1)
    b = float(x1 - x2)
    c = float(x2 * y1 - x1 * y2)
    return a, b, c


def _intersect(l1, l2) -> tuple[float, float] | None:
    """Intersection of two lines given as (a,b,c). Returns None if parallel."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (a2 * c1 - a1 * c2) / det
    return x, y


def _select_extreme_lines(lines_abc, positions, select="two_extreme"):
    """
    From a list of (abc, position) pairs, select the two with min/max position.
    position is the perpendicular offset used to separate top/bottom or left/right.
    """
    if len(lines_abc) < 2:
        return None, None
    paired = sorted(zip(positions, lines_abc))
    return paired[0][1], paired[-1][1]   # (min_pos_line, max_pos_line)


def detect_boundary_hough(edges: np.ndarray, image: np.ndarray, cfg: dict) -> dict:
    """
    Method B: Hough lines → classify → find 4-corner quadrilateral.

    Args:
        edges:  Binary edge map.
        image:  BGR image (for size + debug).
        cfg:    boundary section of config dict.

    Returns:
        dict with keys:
            'corners'   – np.ndarray (4,2) float32 or None
            'lines_h'   – detected horizontal lines (debug)
            'lines_v'   – detected vertical lines (debug)
            'success'   – bool
            'timing_ms' – float
    """
    t0 = time.perf_counter()

    h, w = image.shape[:2]
    angle_tol = cfg.get("hough_angle_tolerance_deg", 15)

    lines = cv2.HoughLinesP(
        edges,
        rho=cfg.get("hough_rho", 1),
        theta=np.deg2rad(cfg.get("hough_theta_deg", 1.0)),
        threshold=cfg.get("hough_threshold", 80),
        minLineLength=cfg.get("hough_min_line_length", 100),
        maxLineGap=cfg.get("hough_max_line_gap", 10),
    )

    lines_h_raw, lines_v_raw = [], []

    if lines is not None:
        for seg in lines:
            x1, y1, x2, y2 = seg[0]
            angle = _angle_deg(x1, y1, x2, y2)
            if angle < angle_tol:           # near-horizontal
                lines_h_raw.append((x1, y1, x2, y2))
            elif angle > (90 - angle_tol):  # near-vertical
                lines_v_raw.append((x1, y1, x2, y2))

    logger.debug("Hough: found %d H-lines, %d V-lines",
                 len(lines_h_raw), len(lines_v_raw))

    if len(lines_h_raw) < 2 or len(lines_v_raw) < 2:
        logger.warning("Hough method: not enough H/V lines (H=%d, V=%d)",
                       len(lines_h_raw), len(lines_v_raw))
        return {
            "corners": None,
            "lines_h": lines_h_raw,
            "lines_v": lines_v_raw,
            "success": False,
            "timing_ms": (time.perf_counter() - t0) * 1000,
        }

    # Convert to abc form and pick the two extreme lines per orientation
    h_abc_list = [_line_to_abc(*seg) for seg in lines_h_raw]
    v_abc_list = [_line_to_abc(*seg) for seg in lines_v_raw]

    # For horizontal lines: position ≈ average y of segment endpoints
    h_positions = [(y1 + y2) / 2 for x1, y1, x2, y2 in lines_h_raw]
    v_positions = [(x1 + x2) / 2 for x1, y1, x2, y2 in lines_v_raw]

    top_line, bot_line = _select_extreme_lines(h_abc_list, h_positions)
    left_line, right_line = _select_extreme_lines(v_abc_list, v_positions)

    if None in (top_line, bot_line, left_line, right_line):
        return {
            "corners": None,
            "lines_h": lines_h_raw,
            "lines_v": lines_v_raw,
            "success": False,
            "timing_ms": (time.perf_counter() - t0) * 1000,
        }

    # Compute 4 intersection points
    tl = _intersect(top_line, left_line)
    tr = _intersect(top_line, right_line)
    br = _intersect(bot_line, right_line)
    bl = _intersect(bot_line, left_line)

    if None in (tl, tr, br, bl):
        logger.warning("Hough method: parallel lines prevented intersection")
        return {
            "corners": None,
            "lines_h": lines_h_raw,
            "lines_v": lines_v_raw,
            "success": False,
            "timing_ms": (time.perf_counter() - t0) * 1000,
        }

    corners = np.array([tl, tr, br, bl], dtype=np.float32)

    # Validate: corners must be within a reasonable margin of image bounds
    margin = 0.15  # allow 15% outside image (clipping)
    if not all(
        -margin * w <= pt[0] <= (1 + margin) * w and
        -margin * h <= pt[1] <= (1 + margin) * h
        for pt in corners
    ):
        logger.warning("Hough method: corners out of image bounds, rejecting")
        return {
            "corners": None,
            "lines_h": lines_h_raw,
            "lines_v": lines_v_raw,
            "success": False,
            "timing_ms": (time.perf_counter() - t0) * 1000,
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.debug("Hough method: corners found in %.1f ms", elapsed_ms)

    return {
        "corners": corners,
        "lines_h": lines_h_raw,
        "lines_v": lines_v_raw,
        "success": True,
        "timing_ms": elapsed_ms,
    }
