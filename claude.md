# Document Scanner – Perspective Rectification (CV Course Project)

## Project Overview
Course project for Computer Vision (Fundamental CV / Digital Image Processing).
**Topic:** Automatic Document Scanner and Perspective Rectification (Project 2 from course list).

**Goal:** Build a system that converts a handheld photo of a paper document into a flat, readable scan with corrected perspective and improved contrast — WITHOUT using YOLO or any heavy deep-learning detector (another group is using YOLO).

**Group:** up to 3 members | Dataset: self-collected ~150–200 images on Google Drive.

**Google Drive dataset:**
https://drive.google.com/drive/folders/1wV1dtxfY7BT89JnTgSiHK97ePn66y_Sy

---

## Pipeline (fixed, follows course spec exactly)

```
Input image
    → 1. Preprocessing        (resize, denoise, color normalize)
    → 2. Edge Extraction      (Canny with auto thresholds)
    → 3. Document Contour     (Method A: largest quadrilateral contour)
       OR Quad Detection      (Method B: Hough-line intersection quad)
    → 4. Corner Ordering      (TL → TR → BR → BL)
    → 5. Perspective Transform (cv2.getPerspectiveTransform + warpPerspective)
    → 6. Binarization /
         Enhancement          (Otsu / Adaptive / CLAHE; grayscale / color-preserve)
    → 7. Output quality check + save
```

---

## Method Comparisons Required (course requirement)

| Stage | Method A (Baseline) | Method B (Alternative) | Method C |
|---|---|---|---|
| Boundary detection | Canny + largest contour | Hough line-based quadrilateral | — |
| Binarization | Otsu | Adaptive threshold (Gaussian) | CLAHE preprocessing |
| Enhancement | Grayscale only | Color-preserving scan | — |

---

## Evaluation Metrics
- **Boundary detection success rate** – ratio of images where 4 corners are correctly found
- **Corner IoU** – intersection-over-union of detected quad vs ground-truth quad (annotated)
- **Geometric correction quality** – qualitative visual panels
- **OCR accuracy** – pytesseract word accuracy before vs after scanning (on test subset)
- **Runtime** – ms per image for each method

---

## Project Structure

```
document-scanner-perspective-rectification/
├── claude.md                   ← THIS FILE (project context for Claude)
├── requirements.txt
├── README.md
├── configs/
│   └── default_config.yaml     ← all tunable parameters in one place
├── src/                        ← core library modules (imported by everything else)
│   ├── __init__.py
│   ├── preprocessing.py        ← resize, denoise, normalize
│   ├── edge_detection.py       ← Canny (auto + manual), Sobel comparison
│   ├── contour_detection.py    ← Method A: contour-based document boundary
│   ├── quadrilateral_detection.py ← Method B: Hough-line quad detection
│   ├── corner_ordering.py      ← order 4 pts to [TL, TR, BR, BL]
│   ├── perspective_transform.py ← warpPerspective, output size estimation
│   ├── binarization.py         ← Otsu, Adaptive, CLAHE
│   ├── enhancement.py          ← grayscale vs color-preserving
│   ├── pipeline.py             ← full pipeline orchestrator (config-driven)
│   └── evaluation.py           ← IoU, OCR accuracy, detection rate metrics
├── experiments/                ← standalone scripts to run each comparison
│   ├── exp1_boundary_detection.py
│   ├── exp2_binarization.py
│   └── exp3_enhancement.py
├── scripts/
│   ├── download_from_drive.py  ← gdown-based dataset download
│   ├── annotate_corners.py     ← OpenCV GUI to click 4 corners → saves JSON
│   ├── batch_process.py        ← process entire folder, save results + CSV log
│   └── evaluate_ocr.py         ← pytesseract OCR accuracy before/after
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_pipeline_demo.ipynb
│   ├── 03_method_comparison.ipynb
│   └── 04_evaluation_results.ipynb
├── app/
│   └── demo.py                 ← Streamlit web demo (single image + batch)
├── data/
│   ├── raw/
│   │   ├── train/              ← ~120 images
│   │   ├── val/                ← ~20 images
│   │   └── test/               ← ~30 images (has corner annotations)
│   ├── annotations/            ← JSON files: {image_name: [[x1,y1],...,[x4,y4]]}
│   ├── processed/              ← intermediate debug images
│   └── output/                 ← final scanned images
└── results/
    ├── tables/                 ← CSV comparison tables
    ├── figures/                ← saved figure panels for report
    └── logs/                   ← per-run processing logs
```

---

## Key Technical Decisions

- **No YOLO, no deep detector** – all boundary detection is classical CV (contour + Hough lines).
- **No deep binarization** – only classical: Otsu, adaptive threshold, CLAHE.
- **Config-driven pipeline** – `configs/default_config.yaml` controls all parameters; experiments override specific keys.
- **Annotation format** – JSON, one file per image: `{"corners": [[x,y], [x,y], [x,y], [x,y]]}` in TL→TR→BR→BL order.
- **Batch mode** – `scripts/batch_process.py` processes a whole folder; output CSV has per-image stats.
- **Streamlit demo** – `app/demo.py` lets the instructor upload one image and see all method variants side-by-side.

---

## Dependencies (key)
- `opencv-python` – all image processing
- `numpy` – array ops
- `scikit-image` – supplementary morphology, SSIM
- `pytesseract` – OCR accuracy evaluation
- `gdown` – Google Drive download
- `streamlit` – demo UI
- `pandas` – result tables
- `matplotlib` – plotting in notebooks
- `pyyaml` – config loading

---

## Coding Conventions
- All `src/` modules expose a clean function API; no `if __name__ == "__main__"` logic inside.
- All parameters default from `default_config.yaml`; callers may override via dict.
- Functions log timing via Python `logging` (not `print`).
- Images always passed as `np.ndarray` (BGR uint8) unless noted.
- Return types: always include the processed image AND a metadata dict with intermediate info.

---

## Dataset Collection Notes
- Paper sizes: A4, A5, notebook pages, receipts, forms
- Backgrounds: wooden desk, white table, carpet, dark surface
- Conditions: natural light, artificial light, mixed light, partial shadow
- Angles: slight skew (5–15°), moderate (15–45°), steep (45–60°)
- Target: 150–200 images total; at least 30 in test set with manual corner annotation
