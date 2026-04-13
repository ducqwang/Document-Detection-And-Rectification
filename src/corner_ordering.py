"""
Corner ordering module.

Given 4 detected corner points (in any order), reorder them to:
    [Top-Left, Top-Right, Bottom-Right, Bottom-Left]

Two methods:
    sum_diff  – classic: TL=min(x+y), BR=max(x+y), TR=min(y-x), BL=max(y-x)
    angle_sort – sort by angle from centroid (0°=right, going CCW)
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def order_corners_sum_diff(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 points [TL, TR, BR, BL] using coordinate sums and differences.

    Works reliably for near-rectangular documents that are not heavily rotated.

    Args:
        pts: shape (4, 2) float32.

    Returns:
        ordered: shape (4, 2) float32 – [TL, TR, BR, BL].
    """
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)        # x + y
    rect[0] = pts[np.argmin(s)]   # TL: smallest sum
    rect[2] = pts[np.argmax(s)]   # BR: largest sum

    diff = np.diff(pts, axis=1).flatten()  # y - x
    rect[1] = pts[np.argmin(diff)]  # TR: smallest diff
    rect[3] = pts[np.argmax(diff)]  # BL: largest diff

    return rect


def order_corners_angle(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 points by angle from centroid, starting from top-left.

    More robust when document is rotated significantly.

    Returns [TL, TR, BR, BL].
    """
    pts = pts.reshape(4, 2)
    centroid = pts.mean(axis=0)

    # Angle from centroid; shift so 0° is "up-left" quadrant
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    # Sort clockwise starting from top-left: shift angles by -135°
    angles_shifted = (np.degrees(angles) + 225) % 360
    order = np.argsort(angles_shifted)

    # order gives: TL, TR, BR, BL (clockwise from TL)
    return pts[order].astype(np.float32)


def order_corners(pts: np.ndarray, method: str = "sum_diff") -> np.ndarray:
    """
    Reorder 4 corner points to [TL, TR, BR, BL].

    Args:
        pts:    shape (4, 2) float32.
        method: 'sum_diff' or 'angle_sort'.

    Returns:
        ordered corners, shape (4, 2) float32.
    """
    if pts is None or len(pts) != 4:
        raise ValueError("order_corners expects exactly 4 points")

    if method == "sum_diff":
        ordered = order_corners_sum_diff(pts)
    elif method == "angle_sort":
        ordered = order_corners_angle(pts)
    else:
        raise ValueError(f"Unknown corner ordering method: {method!r}")

    logger.debug("Corner order [TL,TR,BR,BL]: %s", ordered.tolist())
    return ordered
