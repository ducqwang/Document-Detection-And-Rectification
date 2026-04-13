"""
Perspective transform module.

Given 4 ordered corners [TL, TR, BR, BL], compute the output image size
and apply cv2.getPerspectiveTransform + cv2.warpPerspective.

Output size strategies:
    max_sides  – output W = max(top-edge, bottom-edge), H = max(left-edge, right-edge)
    a4_ratio   – force A4 aspect ratio (1:√2), keep larger dimension
    fixed      – use fixed_width × fixed_height from config
"""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _side_length(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p2 - p1))


def compute_output_size(corners: np.ndarray, cfg: dict) -> tuple[int, int]:
    """
    Estimate output (width, height) for the warped document.

    corners: [TL, TR, BR, BL] shape (4,2).
    """
    tl, tr, br, bl = corners

    strategy = cfg.get("output_size_method", "max_sides")

    if strategy == "fixed":
        w = int(cfg.get("fixed_width", 794))
        h = int(cfg.get("fixed_height", 1123))
        return w, h

    # Measure actual side lengths in the input image
    top_w = _side_length(tl, tr)
    bot_w = _side_length(bl, br)
    left_h = _side_length(tl, bl)
    right_h = _side_length(tr, br)

    max_w = int(max(top_w, bot_w))
    max_h = int(max(left_h, right_h))

    if strategy == "max_sides":
        return max_w, max_h

    if strategy == "a4_ratio":
        ratio = cfg.get("a4_ratio", 1.4142)  # h/w for portrait A4
        if max_h > max_w:  # portrait
            h = max_h
            w = int(round(h / ratio))
        else:  # landscape
            w = max_w
            h = int(round(w / ratio))
        return w, h

    raise ValueError(f"Unknown output_size_method: {strategy!r}")


def perspective_transform(image: np.ndarray, corners: np.ndarray, cfg: dict) -> dict:
    """
    Apply perspective warp to obtain a top-down (rectified) document image.

    Args:
        image:   BGR uint8 input image.
        corners: np.ndarray (4,2) float32 – [TL, TR, BR, BL] in image coords.
        cfg:     perspective section of config dict.

    Returns:
        dict with keys:
            'warped'      – BGR uint8 warped image
            'output_size' – (width, height) tuple
            'M'           – 3×3 perspective transform matrix
            'timing_ms'   – float
    """
    t0 = time.perf_counter()

    out_w, out_h = compute_output_size(corners, cfg)

    dst_pts = np.array([
        [0,         0        ],
        [out_w - 1, 0        ],
        [out_w - 1, out_h - 1],
        [0,         out_h - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst_pts)
    warped = cv2.warpPerspective(image, M, (out_w, out_h),
                                 flags=cv2.INTER_LINEAR)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.debug("Perspective transform: output %dx%d in %.1f ms",
                 out_w, out_h, elapsed_ms)

    return {
        "warped": warped,
        "output_size": (out_w, out_h),
        "M": M,
        "timing_ms": elapsed_ms,
    }
