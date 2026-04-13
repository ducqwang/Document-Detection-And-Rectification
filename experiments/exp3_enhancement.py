"""
Experiment 3 – Enhancement Mode Comparison
==========================================
Compare two output modes:
    grayscale – binarized grayscale scan (classic photocopy look)
    color     – color-preserving scan (white balance + CLAHE + sharpen)

Metrics:
    - PSNR / SSIM vs a "clean reference" (not always available → qualitative)
    - Mean brightness, contrast score, colorfulness score
    - Runtime

Usage:
    python experiments/exp3_enhancement.py \
        --input  data/raw/test/ \
        --output results/
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import DocumentScannerPipeline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def colorfulness_score(bgr: np.ndarray) -> float:
    """
    Colorfulness metric (Hasler & Süsstrunk, 2003).
    Returns a scalar; higher = more colorful.
    Returns 0 for grayscale images.
    """
    if len(bgr.shape) == 2:
        return 0.0
    b, g, r = cv2.split(bgr.astype(np.float32))
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    std_rg, mean_rg = rg.std(), rg.mean()
    std_yb, mean_yb = yb.std(), yb.mean()
    return float(np.sqrt(std_rg ** 2 + std_yb ** 2) + 0.3 * np.sqrt(mean_rg ** 2 + mean_yb ** 2))


def brightness_score(img: np.ndarray) -> float:
    """Mean pixel brightness (grayscale or converted)."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return float(gray.mean())


def contrast_score(img: np.ndarray) -> float:
    """Std deviation of pixel values."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return float(gray.std())


def make_enhancement_panel(name: str,
                            result_gs: dict, result_color: dict,
                            original: np.ndarray) -> np.ndarray:
    target_h = 500

    def to_bgr_thumb(img):
        if img is None:
            return np.zeros((target_h, 300, 3), dtype=np.uint8)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        scale = target_h / h
        return cv2.resize(img, (int(w * scale), target_h), interpolation=cv2.INTER_AREA)

    col_gs = to_bgr_thumb(result_gs.get("output"))
    cv2.putText(col_gs, "Grayscale scan", (5, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(col_gs, f"bright={brightness_score(result_gs['output'] or col_gs):.1f}",
                (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

    col_cl = to_bgr_thumb(result_color.get("output"))
    cv2.putText(col_cl, "Color scan", (5, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 165, 0), 2)
    cf = colorfulness_score(result_color.get("output") or col_cl)
    cv2.putText(col_cl, f"colorfulness={cf:.1f}", (5, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

    col_orig = to_bgr_thumb(original)
    cv2.putText(col_orig, "Original", (5, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2)

    panel = np.hstack([col_gs, col_cl, col_orig])
    return panel


def run(args):
    input_dir = Path(args.input)
    out_dir = Path(args.output)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures" / "exp3_panels"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in IMG_EXTS
    )
    logger.info("Found %d test images", len(image_paths))

    pipeline = DocumentScannerPipeline()
    rows = []

    for img_path in image_paths:
        original = cv2.imread(str(img_path))

        res_gs = pipeline.process(img_path, overrides={
            "binarization": {"method": "adaptive"},
            "enhancement": {"mode": "grayscale"},
        })
        res_cl = pipeline.process(img_path, overrides={
            "binarization": {"method": "none"},
            "enhancement": {"mode": "color"},
        })

        gs_out = res_gs.get("output")
        cl_out = res_cl.get("output")

        row = {
            "image": img_path.name,
            "gs_success": res_gs["success"],
            "gs_brightness": brightness_score(gs_out) if gs_out is not None else None,
            "gs_contrast": contrast_score(gs_out) if gs_out is not None else None,
            "gs_colorfulness": colorfulness_score(gs_out) if gs_out is not None else None,
            "gs_ms": res_gs["metadata"]["timings"].get("total_ms", 0),
            "color_success": res_cl["success"],
            "color_brightness": brightness_score(cl_out) if cl_out is not None else None,
            "color_contrast": contrast_score(cl_out) if cl_out is not None else None,
            "color_colorfulness": colorfulness_score(cl_out) if cl_out is not None else None,
            "color_ms": res_cl["metadata"]["timings"].get("total_ms", 0),
        }
        rows.append(row)

        panel = make_enhancement_panel(img_path.name,
                                       {"output": gs_out},
                                       {"output": cl_out},
                                       original)
        cv2.imwrite(str(figures_dir / f"{img_path.stem}_enh_panel.jpg"), panel,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        logger.info("%-25s | GS bright=%.1f | Color colorful=%.1f",
                    img_path.name,
                    row["gs_brightness"] or 0,
                    row["color_colorfulness"] or 0)

    csv_path = tables_dir / "exp3_enhancement.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    def safe_mean(lst):
        vals = [v for v in lst if v is not None]
        return np.mean(vals) if vals else float("nan")

    print("\n" + "=" * 60)
    print("EXP 3 – Enhancement Mode Comparison")
    print("=" * 60)
    print(f"{'Metric':<28} {'Grayscale':>12} {'Color':>12}")
    print("-" * 52)
    print(f"{'Mean Brightness':<28} {safe_mean([r['gs_brightness'] for r in rows]):>12.1f} "
          f"{safe_mean([r['color_brightness'] for r in rows]):>12.1f}")
    print(f"{'Mean Contrast':<28} {safe_mean([r['gs_contrast'] for r in rows]):>12.1f} "
          f"{safe_mean([r['color_contrast'] for r in rows]):>12.1f}")
    print(f"{'Mean Colorfulness':<28} {safe_mean([r['gs_colorfulness'] for r in rows]):>12.1f} "
          f"{safe_mean([r['color_colorfulness'] for r in rows]):>12.1f}")
    print(f"{'Mean Runtime (ms)':<28} {safe_mean([r['gs_ms'] for r in rows]):>12.1f} "
          f"{safe_mean([r['color_ms'] for r in rows]):>12.1f}")
    print("=" * 60)
    print(f"CSV → {csv_path}")
    print(f"Panels → {figures_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 3: Enhancement comparison")
    parser.add_argument("--input", default="data/raw/test/")
    parser.add_argument("--output", default="results/")
    run(parser.parse_args())
