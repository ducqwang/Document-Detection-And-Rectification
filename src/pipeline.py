"""
DocumentScannerPipeline – full pipeline orchestrator.

Usage:
    pipeline = DocumentScannerPipeline()                        # default config
    pipeline = DocumentScannerPipeline("configs/my.yaml")       # custom config
    result   = pipeline.process("path/to/image.jpg")
    result   = pipeline.process(bgr_array)

    # Override specific options per call:
    result = pipeline.process("img.jpg", overrides={
        "boundary": {"method": "hough_line"},
        "binarization": {"method": "otsu"},
        "enhancement": {"mode": "color"},
    })

Result dict keys:
    'output'        – final BGR or grayscale scan image
    'success'       – bool (True = 4 corners found and warp succeeded)
    'corners'       – np.ndarray (4,2) float32 corners in input image coords
    'scale_factor'  – factor to map corners back to original image coords
    'metadata'      – timing breakdown per stage + method names used
    'debug'         – dict of intermediate images (if save_debug_images=True)
"""

import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from .binarization import binarize
from .contour_detection import detect_boundary_contour
from .edge_detection import detect_edges
from .enhancement import enhance
from .corner_ordering import order_corners
from .perspective_transform import perspective_transform
from .preprocessing import preprocess
from .quadrilateral_detection import detect_boundary_hough

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = Path(__file__).parent.parent / "configs" / "default_config.yaml"


def _load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else _DEFAULT_CONFIG
    if not cfg_path.exists():
        logger.warning("Config not found at %s, using empty config", cfg_path)
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deep_update(base: dict, override: dict) -> dict:
    """Recursively merge override into base (in-place on base)."""
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


class DocumentScannerPipeline:
    """
    Classical document scanner pipeline.

    All classical CV, no deep learning detector / YOLO.
    Comparison methods are selected via config or per-call overrides.
    """

    def __init__(self, config_path: str | Path | None = None):
        self._base_cfg = _load_config(config_path)

    def _build_cfg(self, overrides: dict | None) -> dict:
        import copy
        cfg = copy.deepcopy(self._base_cfg)
        if overrides:
            _deep_update(cfg, overrides)
        return cfg

    def process(self,
                image: str | Path | np.ndarray,
                overrides: dict | None = None) -> dict:
        """
        Run full pipeline on one image.

        Args:
            image:     File path (str/Path) or BGR np.ndarray.
            overrides: Dict of config overrides (nested, per-section).

        Returns:
            Result dict (see module docstring).
        """
        t_total = time.perf_counter()
        cfg = self._build_cfg(overrides)

        # ── Load image ──────────────────────────────────────────────────────
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image))
            if bgr is None:
                raise FileNotFoundError(f"Cannot read image: {image}")
        else:
            bgr = image.copy()

        debug = {}
        timings = {}

        # ── Step 1: Preprocessing ───────────────────────────────────────────
        io_cfg = cfg.get("io", {})
        pre_cfg = {**cfg.get("preprocessing", {}),
                   "max_image_size": io_cfg.get("max_image_size", 1200)}
        pre = preprocess(bgr, pre_cfg)
        img = pre["image"]
        scale = pre["scale_factor"]
        timings["preprocessing_ms"] = pre["timing_ms"]
        if cfg.get("io", {}).get("save_debug_images", False):
            debug["preprocessed"] = img.copy()

        # ── Step 2: Edge detection ───────────────────────────────────────────
        edge_result = detect_edges(img, cfg.get("edge_detection", {}))
        edges = edge_result["edges"]
        timings["edge_detection_ms"] = edge_result["timing_ms"]
        if cfg.get("io", {}).get("save_debug_images", False):
            debug["edges"] = edges.copy()

        # ── Step 3: Boundary detection ───────────────────────────────────────
        b_cfg = cfg.get("boundary", {})
        b_method = b_cfg.get("method", "contour")

        if b_method == "contour":
            boundary = detect_boundary_contour(edges, img, b_cfg)
        elif b_method == "hough_line":
            boundary = detect_boundary_hough(edges, img, b_cfg)
        elif b_method == "auto":
            # Try contour first; fall back to Hough
            boundary = detect_boundary_contour(edges, img, b_cfg)
            if not boundary["success"]:
                logger.info("Contour failed, falling back to Hough line method")
                boundary = detect_boundary_hough(edges, img, b_cfg)
                b_method = "hough_line"
        else:
            raise ValueError(f"Unknown boundary method: {b_method!r}")

        timings["boundary_ms"] = boundary["timing_ms"]

        if not boundary["success"] or boundary["corners"] is None:
            logger.warning("Boundary detection failed; returning original image")
            return self._failure_result(bgr, timings, b_method, t_total)

        corners_resized = boundary["corners"]

        # ── Step 4: Corner ordering ──────────────────────────────────────────
        co_method = cfg.get("corner_ordering", {}).get("method", "sum_diff")
        corners_ordered = order_corners(corners_resized, method=co_method)

        # ── Step 5: Perspective transform ────────────────────────────────────
        warp_result = perspective_transform(img, corners_ordered,
                                            cfg.get("perspective", {}))
        warped = warp_result["warped"]
        timings["perspective_ms"] = warp_result["timing_ms"]
        if cfg.get("io", {}).get("save_debug_images", False):
            debug["warped"] = warped.copy()

        # ── Step 6: Binarization ─────────────────────────────────────────────
        bin_result = binarize(warped, cfg.get("binarization", {}))
        binarized = bin_result["result"]
        timings["binarization_ms"] = bin_result["timing_ms"]

        # ── Step 7: Enhancement ──────────────────────────────────────────────
        enh_result = enhance(warped, binarized, cfg.get("enhancement", {}))
        output = enh_result["output"]
        timings["enhancement_ms"] = enh_result["timing_ms"]

        timings["total_ms"] = (time.perf_counter() - t_total) * 1000

        # Map corners back to original image coordinates
        corners_original = corners_ordered * scale

        return {
            "output": output,
            "success": True,
            "corners": corners_original,
            "scale_factor": scale,
            "metadata": {
                "boundary_method": b_method,
                "binarization_method": bin_result["method"],
                "enhancement_mode": enh_result["mode"],
                "output_size": warp_result["output_size"],
                "timings": timings,
            },
            "debug": debug,
        }

    @staticmethod
    def _failure_result(original: np.ndarray, timings: dict,
                        b_method: str, t_total: float) -> dict:
        timings["total_ms"] = (time.perf_counter() - t_total) * 1000
        return {
            "output": original,
            "success": False,
            "corners": None,
            "scale_factor": 1.0,
            "metadata": {
                "boundary_method": b_method,
                "binarization_method": None,
                "enhancement_mode": None,
                "output_size": None,
                "timings": timings,
            },
            "debug": {},
        }

    def draw_corners(self, image: np.ndarray, corners: np.ndarray,
                     color: tuple = (0, 255, 0), radius: int = 10) -> np.ndarray:
        """Draw detected corners on a copy of the image (for visualization)."""
        vis = image.copy()
        if corners is None:
            return vis
        pts = corners.astype(np.int32)
        labels = ["TL", "TR", "BR", "BL"]
        for i, (pt, label) in enumerate(zip(pts, labels)):
            cv2.circle(vis, tuple(pt), radius, color, -1)
            cv2.putText(vis, label, (pt[0] + 5, pt[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.polylines(vis, [pts.reshape((-1, 1, 2))], True, color, 2)
        return vis
