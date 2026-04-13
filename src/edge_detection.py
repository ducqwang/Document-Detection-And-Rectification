"""
Edge detection module.

Methods:
    - Canny with automatic threshold (based on image median pixel value)
    - Canny with manual thresholds
    - Sobel (for comparison / visualization only)
"""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def auto_canny(gray: np.ndarray, sigma: float = 0.33) -> tuple[np.ndarray, int, int]:
    """
    Canny edge detection with automatically computed thresholds.

    Thresholds are computed from the median pixel intensity:
        low  = max(0, (1 - sigma) * median)
        high = min(255, (1 + sigma) * median)

    Args:
        gray:  Grayscale image (uint8).
        sigma: Controls threshold spread around median. Default 0.33.

    Returns:
        (edges, low_threshold, high_threshold)
    """
    median_val = float(np.median(gray))
    low = int(max(0, (1.0 - sigma) * median_val))
    high = int(min(255, (1.0 + sigma) * median_val))
    edges = cv2.Canny(gray, low, high)
    logger.debug("Auto Canny: median=%.1f, low=%d, high=%d", median_val, low, high)
    return edges, low, high


def manual_canny(gray: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """Canny with manually specified thresholds."""
    return cv2.Canny(gray, low, high)


def sobel_edges(gray: np.ndarray) -> np.ndarray:
    """
    Sobel edge map (magnitude), normalized to [0, 255].
    Used for comparison / report visualization, not for boundary detection.
    """
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)


def detect_edges(image: np.ndarray, cfg: dict) -> dict:
    """
    Run edge detection on a preprocessed BGR image.

    Args:
        image: BGR uint8 (already preprocessed / resized).
        cfg:   edge_detection section of config.

    Returns:
        dict with keys:
            'edges'       – binary edge map (uint8, 0 or 255)
            'gray'        – grayscale image used for detection
            'method'      – string name of method used
            'timing_ms'   – elapsed ms
    """
    t0 = time.perf_counter()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur_k = cfg.get("blur_kernel", 5)
    if blur_k % 2 == 0:
        blur_k += 1
    blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)

    method = cfg.get("method", "canny")

    if method == "canny":
        if cfg.get("canny_auto_threshold", True):
            edges, low, high = auto_canny(blurred, sigma=cfg.get("canny_sigma", 0.33))
        else:
            low = cfg.get("canny_low", 50)
            high = cfg.get("canny_high", 150)
            edges = manual_canny(blurred, low=low, high=high)
    elif method == "sobel":
        edges = sobel_edges(blurred)
        # Threshold Sobel to get binary map
        _, edges = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)
    else:
        raise ValueError(f"Unknown edge detection method: {method!r}")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.debug("Edge detection (%s) done in %.1f ms", method, elapsed_ms)

    return {
        "edges": edges,
        "gray": gray,
        "method": method,
        "timing_ms": elapsed_ms,
    }
