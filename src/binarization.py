"""
Binarization module.

Three methods compared in the project:
    otsu       – global Otsu thresholding on grayscale
    adaptive   – Gaussian adaptive thresholding (local window)
    clahe      – CLAHE preprocessing → Otsu (best for uneven lighting / colored docs)
    none       – skip binarization (used for color-preserving enhancement mode)

All methods accept a BGR image and return a grayscale/binary uint8 image.
"""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def binarize_otsu(image: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Convert to grayscale + Otsu global threshold.

    Returns:
        (binary_image, threshold_value)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh_val, binary = cv2.threshold(gray, 0, 255,
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    logger.debug("Otsu threshold: %d", thresh_val)
    return binary, int(thresh_val)


def binarize_adaptive(image: np.ndarray,
                      block_size: int = 11,
                      c: int = 2) -> np.ndarray:
    """
    Convert to grayscale + Gaussian adaptive thresholding.

    Each pixel is thresholded against the local Gaussian-weighted mean
    within a (block_size × block_size) neighbourhood minus constant C.

    Args:
        block_size: size of local neighbourhood (must be odd, > 1).
        c:          constant subtracted from local mean.

    Returns:
        binary_image (uint8)
    """
    if block_size % 2 == 0:
        block_size += 1
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )
    return binary


def binarize_clahe(image: np.ndarray,
                   clip_limit: float = 3.0,
                   tile_grid: tuple[int, int] = (8, 8)) -> tuple[np.ndarray, int]:
    """
    CLAHE on L-channel → Otsu threshold.

    Handles documents with strong shadows or color backgrounds better than
    plain Otsu because CLAHE locally normalizes contrast first.

    Returns:
        (binary_image, otsu_threshold_after_clahe)
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    thresh_val, binary = cv2.threshold(l_eq, 0, 255,
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    logger.debug("CLAHE+Otsu threshold: %d", thresh_val)
    return binary, int(thresh_val)


def binarize(image: np.ndarray, cfg: dict) -> dict:
    """
    Apply the configured binarization method.

    Args:
        image: BGR uint8 (warped document image).
        cfg:   binarization section of config dict.

    Returns:
        dict with keys:
            'result'      – binarized (or grayscale) uint8 image
            'method'      – method name used
            'threshold'   – threshold value (Otsu/CLAHE) or None (adaptive)
            'timing_ms'   – float
    """
    t0 = time.perf_counter()
    method = cfg.get("method", "adaptive")
    threshold = None

    if method == "otsu":
        result, threshold = binarize_otsu(image)

    elif method == "adaptive":
        block_size = cfg.get("adaptive_block_size", 11)
        c = cfg.get("adaptive_c", 2)
        result = binarize_adaptive(image, block_size=block_size, c=c)

    elif method == "clahe":
        clip_limit = cfg.get("clahe_clip_limit", 3.0)
        tile_grid = tuple(cfg.get("clahe_tile_grid", [8, 8]))
        result, threshold = binarize_clahe(image, clip_limit=clip_limit,
                                           tile_grid=tile_grid)

    elif method == "none":
        result = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    else:
        raise ValueError(f"Unknown binarization method: {method!r}")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.debug("Binarization (%s) done in %.1f ms", method, elapsed_ms)

    return {
        "result": result,
        "method": method,
        "threshold": threshold,
        "timing_ms": elapsed_ms,
    }
