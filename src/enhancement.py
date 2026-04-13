"""
Enhancement module.

Two output modes compared in the project:

    grayscale  – Classic photocopy-style scan:
                 binarized grayscale, optional unsharp mask sharpening.

    color      – Color-preserving scan:
                 White balance correction + CLAHE → sharpen.
                 Keeps the document's colors while improving readability.

Both modes receive the warped BGR image and a binarized grayscale image
(from binarization.py) and combine them into the final output.
"""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def unsharp_mask(image: np.ndarray, strength: float = 1.5,
                 blur_kernel: int = 5) -> np.ndarray:
    """
    Unsharp masking: output = image + strength * (image - blurred).

    Works on both grayscale and BGR images.
    """
    blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)
    sharpened = cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def enhance_grayscale(warped_bgr: np.ndarray, binarized_gray: np.ndarray,
                      cfg: dict) -> np.ndarray:
    """
    Grayscale output: return the binarized image (optionally sharpened).

    The binarized image is already grayscale; we optionally apply unsharp masking
    before final output.
    """
    result = binarized_gray.copy()
    if cfg.get("sharpen", True):
        result = unsharp_mask(result, strength=cfg.get("sharpen_strength", 1.5))
    return result


def white_balance_simple(image: np.ndarray) -> np.ndarray:
    """
    Simple white balance: scale each BGR channel so its mean equals the
    overall mean of all three channels.

    Fast and effective for documents shot under artificial lighting.
    """
    result = image.astype(np.float32)
    mean_all = result.mean()
    for c in range(3):
        ch_mean = result[:, :, c].mean()
        if ch_mean > 0:
            result[:, :, c] *= mean_all / ch_mean
    return np.clip(result, 0, 255).astype(np.uint8)


def enhance_color(warped_bgr: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Color-preserving scan output.

    Steps:
        1. Simple white balance
        2. CLAHE on L channel (LAB) for contrast
        3. Optional unsharp masking
    """
    # 1. White balance
    balanced = white_balance_simple(warped_bgr)

    # 2. CLAHE in LAB
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # 3. Sharpen
    if cfg.get("sharpen", True):
        enhanced = unsharp_mask(enhanced, strength=cfg.get("sharpen_strength", 1.5))

    return enhanced


def enhance(warped_bgr: np.ndarray, binarized_gray: np.ndarray, cfg: dict) -> dict:
    """
    Apply the configured enhancement mode.

    Args:
        warped_bgr:     BGR uint8 warped document.
        binarized_gray: Grayscale/binary uint8 from binarization module.
        cfg:            enhancement section of config dict.

    Returns:
        dict with keys:
            'output'    – final output image (grayscale or BGR uint8)
            'mode'      – 'grayscale' or 'color'
            'timing_ms' – float
    """
    t0 = time.perf_counter()
    mode = cfg.get("mode", "color")

    if mode == "grayscale":
        output = enhance_grayscale(warped_bgr, binarized_gray, cfg)
    elif mode == "color":
        output = enhance_color(warped_bgr, cfg)
    else:
        raise ValueError(f"Unknown enhancement mode: {mode!r}")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.debug("Enhancement (%s) done in %.1f ms", mode, elapsed_ms)

    return {
        "output": output,
        "mode": mode,
        "timing_ms": elapsed_ms,
    }
