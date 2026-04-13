"""
Experiment 1 – Boundary Detection Method Comparison
====================================================
Compare:
    Method A: Canny + Largest Contour
    Method B: Hough Line Quadrilateral

For each test image (with ground-truth annotation), runs both methods,
computes Corner IoU and detection success, and saves a comparison panel.

Usage:
    python experiments/exp1_boundary_detection.py \
        --input  data/raw/test/ \
        --annotations data/annotations/ \
        --output results/

Results saved to:
    results/tables/exp1_boundary_detection.csv
    results/figures/exp1_panels/  (side-by-side comparison images)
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
from src.evaluation import evaluate_dataset, corner_iou, load_annotation

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def make_comparison_panel(image_path: Path,
                           result_a: dict, result_b: dict,
                           gt_corners,
                           pipeline: DocumentScannerPipeline) -> np.ndarray:
    """Create a 3-column comparison panel: [Method A] [Method B] [Original+GT]."""
    bgr = cv2.imread(str(image_path))
    h, w = bgr.shape[:2]
    target_h = 500
    scale = target_h / h
    thumb_w = int(w * scale)

    def thumb(img):
        if img is None:
            return np.zeros((target_h, thumb_w, 3), dtype=np.uint8)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.resize(img, (thumb_w, target_h), interpolation=cv2.INTER_AREA)

    # Col 0 – Method A output
    col_a = thumb(result_a.get("output"))
    cv2.putText(col_a, "A: Canny+Contour", (5, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    iou_a = result_a.get("iou")
    ok_a = result_a.get("success", False)
    cv2.putText(col_a, f"IoU={iou_a:.3f}" if iou_a is not None else "FAILED",
                (5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0) if ok_a else (0, 0, 255), 2)

    # Col 1 – Method B output
    col_b = thumb(result_b.get("output"))
    cv2.putText(col_b, "B: Hough Line", (5, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
    iou_b = result_b.get("iou")
    ok_b = result_b.get("success", False)
    cv2.putText(col_b, f"IoU={iou_b:.3f}" if iou_b is not None else "FAILED",
                (5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0) if ok_b else (0, 0, 255), 2)

    # Col 2 – Original with GT corners overlaid
    col_orig = bgr.copy()
    if gt_corners is not None:
        pts = gt_corners.astype(np.int32)
        cv2.polylines(col_orig, [pts.reshape(-1, 1, 2)], True, (0, 0, 255), 2)
        for pt in pts:
            cv2.circle(col_orig, tuple(pt), 8, (0, 0, 255), -1)
    col_orig = thumb(col_orig)
    cv2.putText(col_orig, "Original + GT", (5, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    panel = np.hstack([col_a, col_b, col_orig])
    return panel


def run(args):
    input_dir = Path(args.input)
    ann_dir = Path(args.annotations)
    out_dir = Path(args.output)

    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures" / "exp1_panels"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in IMG_EXTS
    )
    logger.info("Found %d test images in %s", len(image_paths), input_dir)

    pipeline = DocumentScannerPipeline()

    rows = []
    for img_path in image_paths:
        gt = load_annotation(ann_dir / (img_path.stem + ".json"))
        bgr = cv2.imread(str(img_path))
        h, w = bgr.shape[:2]

        # Run Method A
        res_a = pipeline.process(img_path, overrides={"boundary": {"method": "contour"}})
        iou_a = None
        if res_a["success"] and gt is not None:
            iou_a = corner_iou(res_a["corners"], gt, shape=(h, w))

        # Run Method B
        res_b = pipeline.process(img_path, overrides={"boundary": {"method": "hough_line"}})
        iou_b = None
        if res_b["success"] and gt is not None:
            iou_b = corner_iou(res_b["corners"], gt, shape=(h, w))

        row = {
            "image": img_path.name,
            "method_a_success": res_a["success"],
            "method_a_iou": iou_a,
            "method_a_ms": res_a["metadata"]["timings"]["total_ms"],
            "method_b_success": res_b["success"],
            "method_b_iou": iou_b,
            "method_b_ms": res_b["metadata"]["timings"]["total_ms"],
            "has_gt": gt is not None,
        }
        rows.append(row)
        logger.info("%-25s | A: ok=%s iou=%s | B: ok=%s iou=%s",
                    img_path.name,
                    res_a["success"], f"{iou_a:.3f}" if iou_a else "N/A",
                    res_b["success"], f"{iou_b:.3f}" if iou_b else "N/A")

        # Save comparison panel
        panel = make_comparison_panel(img_path,
                                      {**res_a, "iou": iou_a},
                                      {**res_b, "iou": iou_b},
                                      gt, pipeline)
        cv2.imwrite(str(figures_dir / f"{img_path.stem}_panel.jpg"), panel,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Write CSV
    csv_path = tables_dir / "exp1_boundary_detection.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Print summary
    n = len(rows)
    ann_rows = [r for r in rows if r["has_gt"]]
    det_a = sum(1 for r in rows if r["method_a_success"]) / n
    det_b = sum(1 for r in rows if r["method_b_success"]) / n
    iou_a_vals = [r["method_a_iou"] for r in ann_rows if r["method_a_iou"] is not None]
    iou_b_vals = [r["method_b_iou"] for r in ann_rows if r["method_b_iou"] is not None]
    ms_a = np.mean([r["method_a_ms"] for r in rows])
    ms_b = np.mean([r["method_b_ms"] for r in rows])

    print("\n" + "=" * 60)
    print("EXP 1 – Boundary Detection Comparison")
    print("=" * 60)
    print(f"{'Metric':<30} {'Method A':>12} {'Method B':>12}")
    print("-" * 56)
    print(f"{'Detection Rate':<30} {det_a:>11.1%} {det_b:>11.1%}")
    print(f"{'Mean Corner IoU':<30} "
          f"{np.mean(iou_a_vals):>11.3f} {np.mean(iou_b_vals):>11.3f}"
          if (iou_a_vals and iou_b_vals) else
          f"{'Mean Corner IoU':<30} {'N/A':>12} {'N/A':>12}")
    print(f"{'Mean Runtime (ms)':<30} {ms_a:>11.1f} {ms_b:>11.1f}")
    print("=" * 60)
    print(f"CSV saved to: {csv_path}")
    print(f"Panels saved to: {figures_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 1: Boundary detection comparison")
    parser.add_argument("--input", default="data/raw/test/",
                        help="Directory of test images")
    parser.add_argument("--annotations", default="data/annotations/",
                        help="Directory of JSON annotation files")
    parser.add_argument("--output", default="results/",
                        help="Output directory for tables and figures")
    run(parser.parse_args())
