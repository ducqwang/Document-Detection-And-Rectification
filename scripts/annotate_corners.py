"""
Corner Annotation Tool
======================
OpenCV GUI to manually click the 4 corners of a document in each image,
creating JSON ground-truth files for evaluation.

Usage:
    python scripts/annotate_corners.py \
        --input  data/raw/test/ \
        --output data/annotations/

Controls:
    Left-click  – add a corner point (up to 4)
    r           – reset current image (clear points)
    Enter / n   – save current points and move to next image
    q           – quit and skip remaining images
    Backspace   – remove last point

Corner order expected: TL → TR → BR → BL  (the tool labels each click)
"""

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
CORNER_LABELS = ["TL", "TR", "BR", "BL"]
COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]


class AnnotationState:
    def __init__(self):
        self.points: list[tuple[int, int]] = []
        self.done = False
        self.skip = False
        self.quit = False


def draw_state(canvas: np.ndarray, state: AnnotationState,
               img_name: str, total: int, idx: int) -> np.ndarray:
    vis = canvas.copy()
    n = len(state.points)

    # Draw guide text
    status = f"[{idx+1}/{total}] {img_name}  |  Click {CORNER_LABELS[n] if n < 4 else 'done!'}"
    cv2.putText(vis, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, "Enter=save  r=reset  Backspace=undo  q=quit",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Draw points
    for i, (x, y) in enumerate(state.points):
        color = COLORS[i]
        cv2.circle(vis, (x, y), 7, color, -1)
        cv2.putText(vis, CORNER_LABELS[i], (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Draw polygon if 4 points
    if len(state.points) == 4:
        pts = np.array(state.points, dtype=np.int32)
        cv2.polylines(vis, [pts.reshape(-1, 1, 2)], True, (0, 255, 255), 2)
        cv2.putText(vis, "4 corners set – press Enter to save",
                    (10, vis.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return vis


def annotate_image(img_path: Path, ann_path: Path,
                   idx: int, total: int) -> bool:
    """
    Open annotation window for one image.

    Returns:
        True  – annotation saved (or already exists)
        False – user pressed 'q' to quit
    """
    if ann_path.exists():
        logger.info("Already annotated: %s – skipping", img_path.name)
        return True

    image = cv2.imread(str(img_path))
    if image is None:
        logger.warning("Cannot read image: %s", img_path)
        return True  # skip but don't quit

    # Resize for display (keep aspect ratio, max height 800)
    h, w = image.shape[:2]
    max_h = 800
    disp_scale = min(1.0, max_h / h)
    disp_h = int(h * disp_scale)
    disp_w = int(w * disp_scale)
    canvas = cv2.resize(image, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    state = AnnotationState()
    win_name = "Corner Annotation"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(state.points) < 4:
            state.points.append((x, y))

    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        vis = draw_state(canvas, state, img_path.name, total, idx)
        cv2.imshow(win_name, vis)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            state.points.clear()
        elif key == 8:  # Backspace
            if state.points:
                state.points.pop()
        elif key in (13, ord("n")):  # Enter or 'n'
            if len(state.points) == 4:
                # Map back to original image coordinates
                orig_pts = [(int(x / disp_scale), int(y / disp_scale))
                            for x, y in state.points]
                ann_path.parent.mkdir(parents=True, exist_ok=True)
                with open(ann_path, "w", encoding="utf-8") as f:
                    json.dump({"corners": orig_pts,
                               "image": img_path.name,
                               "display_scale": disp_scale}, f, indent=2)
                logger.info("Saved annotation: %s", ann_path)
                break
            else:
                logger.warning("Need exactly 4 corners (have %d)", len(state.points))
        elif key == ord("q"):
            state.quit = True
            break

    cv2.destroyWindow(win_name)
    return not state.quit


def run(args):
    input_dir = Path(args.input)
    ann_dir = Path(args.output)

    image_paths = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in IMG_EXTS
    )
    if not image_paths:
        logger.error("No images found in %s", input_dir)
        return

    total = len(image_paths)
    logger.info("Found %d images to annotate", total)

    for idx, img_path in enumerate(image_paths):
        ann_path = ann_dir / (img_path.stem + ".json")
        ok = annotate_image(img_path, ann_path, idx, total)
        if not ok:
            logger.info("User quit at image %d/%d", idx + 1, total)
            break

    # Summary
    annotated = sum(1 for p in image_paths
                    if (ann_dir / (p.stem + ".json")).exists())
    print(f"\nAnnotation complete: {annotated}/{total} images annotated")
    print(f"Annotations saved to: {ann_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manual corner annotation tool")
    parser.add_argument("--input", default="data/raw/test/",
                        help="Directory of images to annotate")
    parser.add_argument("--output", default="data/annotations/",
                        help="Directory to save JSON annotation files")
    run(parser.parse_args())
