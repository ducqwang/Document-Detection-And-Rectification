"""
Evaluation module.

Metrics used in the project:
    1. Detection Rate    – % of test images where 4 corners found successfully
    2. Corner IoU        – IoU between detected quadrilateral and GT quadrilateral
    3. OCR Accuracy      – Word Error Rate using pytesseract (before/after scan)
    4. Runtime           – ms per image per stage

Helper:
    quad_to_mask()  – rasterize a quadrilateral to a binary mask for IoU
    corner_iou()    – compute IoU of two quads (4×2 arrays)
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ── Quadrilateral IoU ─────────────────────────────────────────────────────────

def quad_to_mask(pts: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """
    Rasterize a quadrilateral to a binary mask of given (height, width).

    Args:
        pts:   (4, 2) float32 polygon vertices.
        shape: (height, width) of output mask.

    Returns:
        uint8 mask (0 or 255).
    """
    mask = np.zeros(shape, dtype=np.uint8)
    pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts_int], 255)
    return mask


def corner_iou(pred_pts: np.ndarray, gt_pts: np.ndarray,
               shape: tuple[int, int]) -> float:
    """
    Compute Intersection-over-Union between two quadrilaterals.

    Args:
        pred_pts: (4, 2) predicted corners.
        gt_pts:   (4, 2) ground-truth corners.
        shape:    (height, width) used for rasterization.

    Returns:
        IoU in [0, 1].
    """
    pred_mask = quad_to_mask(pred_pts, shape)
    gt_mask = quad_to_mask(gt_pts, shape)

    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()

    if union == 0:
        return 0.0
    return float(intersection) / float(union)


# ── Ground-truth annotation loading ──────────────────────────────────────────

def load_annotation(annotation_path: str | Path) -> Optional[np.ndarray]:
    """
    Load corner annotation from a JSON file.

    Expected JSON format:
        {"corners": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]}
    Corner order: TL → TR → BR → BL.

    Returns:
        np.ndarray (4, 2) float32, or None if file not found.
    """
    p = Path(annotation_path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    corners = np.array(data["corners"], dtype=np.float32)
    if corners.shape != (4, 2):
        raise ValueError(f"Bad annotation shape {corners.shape} in {p}")
    return corners


# ── OCR Accuracy ──────────────────────────────────────────────────────────────

def _words(text: str) -> list[str]:
    return [w.strip() for w in text.split() if w.strip()]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """
    Word Error Rate (WER) = (S + D + I) / N  using dynamic programming.

    Lower is better; 0.0 = perfect match.
    """
    ref = _words(reference)
    hyp = _words(hypothesis)
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0

    # Edit distance on word level
    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    for i in range(len(ref) + 1):
        d[i, 0] = i
    for j in range(len(hyp) + 1):
        d[0, j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1,      # deletion
                          d[i, j - 1] + 1,      # insertion
                          d[i - 1, j - 1] + cost)  # substitution
    return d[len(ref), len(hyp)] / len(ref)


def ocr_text(image: np.ndarray, lang: str = "eng",
             config: str = "--psm 6") -> str:
    """
    Run Tesseract OCR on a grayscale or BGR image.

    Returns empty string if pytesseract is not installed.
    """
    try:
        import pytesseract
    except ImportError:
        logger.warning("pytesseract not installed; OCR skipped")
        return ""

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return pytesseract.image_to_string(gray, lang=lang, config=config)


# ── Batch evaluation ──────────────────────────────────────────────────────────

def evaluate_dataset(
    pipeline,
    image_paths: list[Path],
    annotation_dir: Path,
    overrides: dict | None = None,
    iou_threshold: float = 0.85,
) -> dict:
    """
    Evaluate the pipeline on a list of images with ground-truth annotations.

    Args:
        pipeline:       DocumentScannerPipeline instance.
        image_paths:    List of image file paths.
        annotation_dir: Directory containing JSON annotation files.
        overrides:      Config overrides passed to pipeline.process().
        iou_threshold:  IoU above which detection is counted as "success".

    Returns:
        dict with aggregate metrics:
            'detection_rate'    – fraction of images with corners found
            'mean_iou'          – mean corner IoU over annotated images
            'annotated_count'   – number of images with GT annotations
            'success_count'     – number where detection succeeded
            'mean_total_ms'     – average runtime ms per image
            'per_image'         – list of per-image result dicts
    """
    per_image = []
    success_count = 0
    iou_values = []
    total_ms_values = []

    for img_path in image_paths:
        ann_path = annotation_dir / (img_path.stem + ".json")
        gt_corners = load_annotation(ann_path)

        result = pipeline.process(img_path, overrides=overrides)
        ok = result["success"]
        if ok:
            success_count += 1

        total_ms = result["metadata"]["timings"].get("total_ms", 0.0)
        total_ms_values.append(total_ms)

        iou = None
        if ok and gt_corners is not None:
            h, w = cv2.imread(str(img_path)).shape[:2]
            pred = result["corners"]
            iou = corner_iou(pred, gt_corners, shape=(h, w))
            iou_values.append(iou)

        per_image.append({
            "image": img_path.name,
            "success": ok,
            "iou": iou,
            "total_ms": total_ms,
        })
        logger.info("%s | success=%s | iou=%.3f | %.1f ms",
                    img_path.name, ok, iou if iou is not None else -1, total_ms)

    n = len(image_paths)
    return {
        "detection_rate": success_count / n if n else 0.0,
        "mean_iou": float(np.mean(iou_values)) if iou_values else None,
        "annotated_count": len(iou_values),
        "success_count": success_count,
        "total_images": n,
        "mean_total_ms": float(np.mean(total_ms_values)) if total_ms_values else 0.0,
        "iou_threshold": iou_threshold,
        "high_iou_rate": (
            sum(1 for v in iou_values if v >= iou_threshold) / len(iou_values)
            if iou_values else None
        ),
        "per_image": per_image,
    }
