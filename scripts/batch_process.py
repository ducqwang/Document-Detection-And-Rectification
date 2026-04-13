"""
Batch Processing Script
=======================
Process an entire folder of images through the document scanner pipeline
and save results + a CSV log.

Usage:
    python scripts/batch_process.py \
        --input  data/raw/test/ \
        --output data/output/ \
        [--boundary-method contour|hough_line|auto] \
        [--binarization   otsu|adaptive|clahe] \
        [--enhancement    grayscale|color] \
        [--save-debug]

Output:
    data/output/<stem>_scanned.<ext>   for each image
    results/tables/batch_results.csv   summary table
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import DocumentScannerPipeline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def run(args):
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in IMG_EXTS
    )
    if not image_paths:
        logger.error("No images found in %s", input_dir)
        return

    logger.info("Found %d images in %s", len(image_paths), input_dir)

    overrides = {
        "boundary": {"method": args.boundary_method},
        "binarization": {"method": args.binarization},
        "enhancement": {"mode": args.enhancement},
        "io": {"save_debug_images": args.save_debug},
    }

    pipeline = DocumentScannerPipeline()
    rows = []

    for idx, img_path in enumerate(image_paths):
        logger.info("[%d/%d] Processing %s", idx + 1, len(image_paths), img_path.name)

        try:
            result = pipeline.process(img_path, overrides=overrides)
        except Exception as exc:
            logger.error("Failed on %s: %s", img_path.name, exc)
            rows.append({
                "image": img_path.name,
                "success": False,
                "boundary_method": args.boundary_method,
                "binarization": args.binarization,
                "enhancement": args.enhancement,
                "total_ms": None,
                "error": str(exc),
            })
            continue

        if result["success"]:
            out_name = img_path.stem + "_scanned" + img_path.suffix
            out_path = output_dir / out_name
            cv2.imwrite(str(out_path), result["output"])

            # Optionally save debug images
            if args.save_debug and result.get("debug"):
                dbg_dir = output_dir / "debug" / img_path.stem
                dbg_dir.mkdir(parents=True, exist_ok=True)
                for stage_name, stage_img in result["debug"].items():
                    dbg_path = dbg_dir / f"{stage_name}.jpg"
                    cv2.imwrite(str(dbg_path), stage_img)
        else:
            logger.warning("Detection failed for %s – copying original", img_path.name)
            out_path = output_dir / img_path.name

        meta = result["metadata"]
        timings = meta.get("timings", {})
        rows.append({
            "image": img_path.name,
            "success": result["success"],
            "boundary_method": meta.get("boundary_method"),
            "binarization": meta.get("binarization_method"),
            "enhancement": meta.get("enhancement_mode"),
            "output_w": (meta.get("output_size") or (None, None))[0],
            "output_h": (meta.get("output_size") or (None, None))[1],
            "preprocess_ms": timings.get("preprocessing_ms"),
            "edge_ms": timings.get("edge_detection_ms"),
            "boundary_ms": timings.get("boundary_ms"),
            "perspective_ms": timings.get("perspective_ms"),
            "binarization_ms": timings.get("binarization_ms"),
            "enhancement_ms": timings.get("enhancement_ms"),
            "total_ms": timings.get("total_ms"),
            "error": None,
        })

    # Write CSV
    csv_path = tables_dir / "batch_results.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    # Print summary
    n = len(rows)
    n_ok = sum(1 for r in rows if r["success"])
    ms_vals = [r["total_ms"] for r in rows if r["total_ms"] is not None]
    import numpy as np
    print("\n" + "=" * 55)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 55)
    print(f"  Total images     : {n}")
    print(f"  Successful scans : {n_ok} ({n_ok/n:.1%})")
    print(f"  Failed           : {n - n_ok}")
    if ms_vals:
        print(f"  Mean runtime     : {np.mean(ms_vals):.1f} ms/image")
        print(f"  Min / Max runtime: {min(ms_vals):.1f} / {max(ms_vals):.1f} ms")
    print(f"  Output dir       : {output_dir}")
    print(f"  CSV log          : {csv_path}")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch process images through scanner pipeline")
    parser.add_argument("--input", default="data/raw/test/",
                        help="Input image directory")
    parser.add_argument("--output", default="data/output/",
                        help="Output directory for scanned images")
    parser.add_argument("--boundary-method", default="contour",
                        choices=["contour", "hough_line", "auto"],
                        help="Boundary detection method")
    parser.add_argument("--binarization", default="adaptive",
                        choices=["otsu", "adaptive", "clahe", "none"],
                        help="Binarization method")
    parser.add_argument("--enhancement", default="color",
                        choices=["grayscale", "color"],
                        help="Enhancement mode")
    parser.add_argument("--save-debug", action="store_true",
                        help="Save intermediate debug images")
    run(parser.parse_args())
