"""
Experiment 2 – Binarization Method Comparison
==============================================
Compare three binarization methods on perspective-rectified document images:
    otsu      – global Otsu threshold
    adaptive  – Gaussian adaptive threshold
    clahe     – CLAHE preprocessing + Otsu

Assumes boundary detection is done with the "contour" method (baseline).
Uses SSIM as a proxy for readability quality.

Usage:
    python experiments/exp2_binarization.py \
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
METHODS = ["otsu", "adaptive", "clahe"]
METHOD_LABELS = {
    "otsu": "Otsu",
    "adaptive": "Adaptive\n(Gaussian)",
    "clahe": "CLAHE\n+Otsu",
}


def contrast_score(gray: np.ndarray) -> float:
    """
    Simple contrast score: std deviation of pixel values.
    Higher = more contrast (roughly correlates with binarization quality).
    """
    return float(np.std(gray.astype(np.float32)))


def make_binarization_panel(name: str, results: dict) -> np.ndarray:
    """
    Create a side-by-side panel of [Otsu | Adaptive | CLAHE].
    """
    target_h = 500
    cols = []
    for m in METHODS:
        img = results[m]["output"]
        if img is None:
            img = np.zeros((target_h, 300), dtype=np.uint8)
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = img.shape
        scale = target_h / h
        col = cv2.resize(img, (int(w * scale), target_h),
                         interpolation=cv2.INTER_AREA)
        col_bgr = cv2.cvtColor(col, cv2.COLOR_GRAY2BGR)
        label = METHOD_LABELS[m].replace("\n", " ")
        cv2.putText(col_bgr, label, (5, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
        ms = results[m].get("timing_ms", 0.0)
        score = results[m].get("contrast_score", 0.0)
        cv2.putText(col_bgr, f"contrast={score:.1f}", (5, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
        cv2.putText(col_bgr, f"bin_ms={ms:.1f}", (5, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
        cols.append(col_bgr)
    panel = np.hstack(cols)
    cv2.putText(panel, name, (5, panel.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    return panel


def run(args):
    input_dir = Path(args.input)
    out_dir = Path(args.output)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures" / "exp2_panels"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in IMG_EXTS
    )
    logger.info("Found %d test images", len(image_paths))

    pipeline = DocumentScannerPipeline()
    rows = []

    for img_path in image_paths:
        per_method_results = {}

        for method in METHODS:
            res = pipeline.process(img_path, overrides={
                "boundary": {"method": "contour"},
                "binarization": {"method": method},
                "enhancement": {"mode": "grayscale"},
            })
            output = res.get("output")
            score = None
            bin_ms = None
            if res["success"] and output is not None:
                gray = output if len(output.shape) == 2 else cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
                score = contrast_score(gray)
                bin_ms = res["metadata"]["timings"].get("binarization_ms", 0.0)
            per_method_results[method] = {
                "output": output,
                "contrast_score": score,
                "timing_ms": bin_ms,
                "success": res["success"],
            }

        row = {"image": img_path.name}
        for m in METHODS:
            r = per_method_results[m]
            row[f"{m}_success"] = r["success"]
            row[f"{m}_contrast"] = r["contrast_score"]
            row[f"{m}_ms"] = r["timing_ms"]
        rows.append(row)

        panel = make_binarization_panel(img_path.name, per_method_results)
        cv2.imwrite(str(figures_dir / f"{img_path.stem}_bin_panel.jpg"), panel,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        logger.info("%-25s | Otsu c=%.1f | Adaptive c=%.1f | CLAHE c=%.1f",
                    img_path.name,
                    per_method_results["otsu"]["contrast_score"] or 0,
                    per_method_results["adaptive"]["contrast_score"] or 0,
                    per_method_results["clahe"]["contrast_score"] or 0)

    csv_path = tables_dir / "exp2_binarization.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    print("\n" + "=" * 60)
    print("EXP 2 – Binarization Method Comparison")
    print("=" * 60)
    print(f"{'Metric':<28} {'Otsu':>10} {'Adaptive':>10} {'CLAHE':>10}")
    print("-" * 60)
    for m, label in zip(METHODS, ["Otsu", "Adaptive", "CLAHE"]):
        vals = [r[f"{m}_contrast"] for r in rows if r[f"{m}_contrast"] is not None]
        ms_vals = [r[f"{m}_ms"] for r in rows if r[f"{m}_ms"] is not None]
        print(f"{'Mean Contrast Score':<28} "
              if m == METHODS[0] else " " * 28, end="")
        print(f"{np.mean(vals):>10.2f}", end="")
    print()
    for m in METHODS:
        ms_vals = [r[f"{m}_ms"] for r in rows if r[f"{m}_ms"] is not None]
        print(f"  {m} mean runtime: {np.mean(ms_vals):.1f} ms" if ms_vals else "")
    print("=" * 60)
    print(f"CSV → {csv_path}")
    print(f"Panels → {figures_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 2: Binarization comparison")
    parser.add_argument("--input", default="data/raw/test/")
    parser.add_argument("--output", default="results/")
    run(parser.parse_args())
