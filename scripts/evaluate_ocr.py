"""
OCR Accuracy Evaluation
=======================
Compare Tesseract OCR output on:
    (a) the original (uncorrected) image
    (b) the scanned (perspective-rectified) output

Uses Word Error Rate (WER) as the metric.
Requires a reference text file for each image (or uses image-vs-image diff if
no ground-truth text is available – in which case we report character counts
and a qualitative readability proxy).

Usage:
    python scripts/evaluate_ocr.py \
        --input  data/raw/test/ \
        --output data/output/ \
        [--ref-texts data/reference_texts/]   # optional ground-truth .txt files
        [--lang eng]

Output:
    results/tables/ocr_evaluation.csv
    Console summary table
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import ocr_text, word_error_rate
from src.pipeline import DocumentScannerPipeline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def count_words(text: str) -> int:
    return len([w for w in text.split() if w.strip()])


def run(args):
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    ref_dir = Path(args.ref_texts) if args.ref_texts else None
    lang = args.lang

    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in IMG_EXTS
    )
    if not image_paths:
        logger.error("No images found in %s", input_dir)
        return

    logger.info("Found %d images. OCR language: %s", len(image_paths), lang)

    pipeline = DocumentScannerPipeline()
    rows = []

    for img_path in image_paths:
        # Matching scanned output
        scanned_path = output_dir / (img_path.stem + "_scanned" + img_path.suffix)
        if not scanned_path.exists():
            # Try without _scanned suffix
            scanned_path = output_dir / img_path.name
        if not scanned_path.exists():
            # Run pipeline now
            result = pipeline.process(img_path)
            if result["success"]:
                scanned_img = result["output"]
            else:
                logger.warning("Scan failed for %s, skipping OCR", img_path.name)
                continue
        else:
            scanned_img = cv2.imread(str(scanned_path))

        original_img = cv2.imread(str(img_path))
        if original_img is None:
            continue

        # OCR
        text_original = ocr_text(original_img, lang=lang, config="--psm 6")
        text_scanned = ocr_text(scanned_img, lang=lang, config="--psm 6")

        # Reference text (optional)
        ref_text = None
        wer_original, wer_scanned = None, None
        if ref_dir:
            ref_path = ref_dir / (img_path.stem + ".txt")
            if ref_path.exists():
                with open(ref_path, "r", encoding="utf-8") as f:
                    ref_text = f.read()
                wer_original = word_error_rate(ref_text, text_original)
                wer_scanned = word_error_rate(ref_text, text_scanned)

        words_orig = count_words(text_original)
        words_scan = count_words(text_scanned)

        row = {
            "image": img_path.name,
            "words_original": words_orig,
            "words_scanned": words_scan,
            "word_count_improvement": words_scan - words_orig,
            "has_reference": ref_text is not None,
            "wer_original": wer_original,
            "wer_scanned": wer_scanned,
            "wer_improvement": (
                (wer_original - wer_scanned) if (wer_original and wer_scanned) else None
            ),
        }
        rows.append(row)

        logger.info("%-25s | orig_words=%d scan_words=%d | WER: orig=%s scan=%s",
                    img_path.name, words_orig, words_scan,
                    f"{wer_original:.3f}" if wer_original is not None else "N/A",
                    f"{wer_scanned:.3f}" if wer_scanned is not None else "N/A")

    if not rows:
        logger.warning("No results computed.")
        return

    csv_path = tables_dir / "ocr_evaluation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    import numpy as np

    def safe_mean(lst):
        vals = [v for v in lst if v is not None]
        return np.mean(vals) if vals else None

    wer_rows = [r for r in rows if r["has_reference"]]

    print("\n" + "=" * 60)
    print("OCR EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Images evaluated : {len(rows)}")
    print(f"  With reference   : {len(wer_rows)}")
    wo = safe_mean([r["words_original"] for r in rows])
    ws = safe_mean([r["words_scanned"] for r in rows])
    print(f"  Avg words (orig) : {wo:.1f}" if wo else "  Avg words (orig) : N/A")
    print(f"  Avg words (scan) : {ws:.1f}" if ws else "  Avg words (scan) : N/A")
    if wer_rows:
        wer_o = safe_mean([r["wer_original"] for r in wer_rows])
        wer_s = safe_mean([r["wer_scanned"] for r in wer_rows])
        print(f"  Mean WER (orig)  : {wer_o:.3f}" if wer_o else "")
        print(f"  Mean WER (scan)  : {wer_s:.3f}" if wer_s else "")
        if wer_o and wer_s:
            print(f"  WER improvement  : {wer_o - wer_s:+.3f}")
    print(f"  CSV → {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate OCR accuracy before/after scanning")
    parser.add_argument("--input", default="data/raw/test/",
                        help="Directory of original images")
    parser.add_argument("--output", default="data/output/",
                        help="Directory of scanned output images")
    parser.add_argument("--ref-texts", default=None,
                        help="(Optional) Directory of reference .txt files for WER computation")
    parser.add_argument("--lang", default="eng",
                        help="Tesseract language string, e.g. 'eng' or 'eng+vie'")
    run(parser.parse_args())
