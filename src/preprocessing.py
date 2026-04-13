"""
Preprocessing module.

Responsibilities:
    - Resize image so the longest side ≤ max_size (preserve aspect ratio)
    - Optional Gaussian denoising
    - Optional CLAHE for contrast enhancement before edge detection
"""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def resize_image(image: np.ndarray, max_size: int = 1200) -> tuple[np.ndarray, float]:
    """
    Resize image so the longest dimension ≤ max_size.

    Returns:
        (resized_image, scale_factor)
        scale_factor: original / resized (use to map coordinates back)
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_size:
        return image.copy(), 1.0

    scale = max_size / longest
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    logger.debug("Resized %dx%d → %dx%d (scale=%.3f)", w, h, new_w, new_h, scale)
    return resized, 1.0 / scale  # scale_factor = original/resized


def denoise(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply Gaussian blur to reduce sensor noise."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0,
                tile_grid: tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to a BGR image.

    Converts to LAB, equalizes L channel, converts back to BGR.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    lab_eq = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def preprocess(image: np.ndarray, cfg: dict) -> dict:
    """
    Full preprocessing step.

    Args:
        image: BGR uint8 input image.
        cfg: preprocessing section of config dict.

    Returns:
        dict with keys:
            'image'         – preprocessed BGR image (resized)
            'scale_factor'  – float to map coords back to original
            'timing_ms'     – elapsed time in ms
    """
    t0 = time.perf_counter()

    img = image.copy()

    # 1. Resize
    img, scale_factor = resize_image(img, max_size=cfg.get("max_image_size", 1200))

    # 2. Denoise
    if cfg.get("denoise", True):
        kernel = cfg.get("denoise_kernel", 5)
        img = denoise(img, kernel_size=kernel)

    # 3. Optional CLAHE before detection
    if cfg.get("clahe_before_detect", False):
        img = apply_clahe(
            img,
            clip_limit=cfg.get("clahe_clip_limit", 2.0),
            tile_grid=tuple(cfg.get("clahe_tile_grid", [8, 8])),
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.debug("Preprocessing done in %.1f ms", elapsed_ms)

    return {
        "image": img,
        "scale_factor": scale_factor,
        "timing_ms": elapsed_ms,
    }
