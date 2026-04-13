"""
Document Scanner – Streamlit Demo
==================================
Interactive web demo for the document scanner pipeline.

Features:
    - Upload a single image
    - Choose boundary detection method, binarization, and enhancement mode
    - View all 3 comparison panels side-by-side
    - Download the scanned output

Run:
    streamlit run app/demo.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import DocumentScannerPipeline
from src.edge_detection import detect_edges
from src.preprocessing import preprocess

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Document Scanner – CV Project",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Automatic Document Scanner & Perspective Rectification")
st.markdown(
    "Computer Vision Course Project | "
    "**Classical CV only** (no YOLO, no deep detector)"
)

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Pipeline Settings")

    boundary_method = st.selectbox(
        "Boundary Detection Method",
        ["contour", "hough_line", "auto"],
        index=0,
        help=(
            "**contour**: Canny + largest quadrilateral contour (Method A)\n\n"
            "**hough_line**: Hough line intersection quadrilateral (Method B)\n\n"
            "**auto**: Try contour first, fall back to Hough"
        ),
    )

    binarization = st.selectbox(
        "Binarization Method",
        ["adaptive", "otsu", "clahe", "none"],
        index=0,
        help=(
            "**adaptive**: Gaussian adaptive threshold (best for shadows)\n\n"
            "**otsu**: Global Otsu threshold\n\n"
            "**clahe**: CLAHE preprocessing + Otsu\n\n"
            "**none**: No binarization"
        ),
    )

    enhancement = st.selectbox(
        "Enhancement Mode",
        ["color", "grayscale"],
        index=0,
        help=(
            "**color**: Color-preserving scan (white balance + CLAHE)\n\n"
            "**grayscale**: Classic photocopy-style binary scan"
        ),
    )

    st.markdown("---")
    st.header("Advanced")
    show_intermediate = st.checkbox("Show intermediate steps", value=False)
    compare_all_methods = st.checkbox("Compare all methods side-by-side", value=True)

# ── Main area ─────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a document photo",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded is None:
    st.info("Upload an image of a document (paper, receipt, form, etc.) to get started.")
    st.stop()

# Decode uploaded image
file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
bgr_original = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
if bgr_original is None:
    st.error("Cannot decode image. Please upload a valid JPG or PNG.")
    st.stop()

rgb_original = cv2.cvtColor(bgr_original, cv2.COLOR_BGR2RGB)
st.image(rgb_original, caption="Original uploaded image", use_column_width=True)


# ── Run pipeline ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_pipeline(img_bytes: bytes, b_method: str, binarize: str, enhance: str):
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    pipeline = DocumentScannerPipeline()
    overrides = {
        "boundary": {"method": b_method},
        "binarization": {"method": binarize},
        "enhancement": {"mode": enhance},
        "io": {"save_debug_images": True},
    }
    return pipeline.process(bgr, overrides=overrides)


uploaded.seek(0)
img_bytes = uploaded.read()

with st.spinner("Running pipeline…"):
    result = run_pipeline(img_bytes, boundary_method, binarization, enhancement)

st.markdown("---")

if not result["success"]:
    st.error(
        "Document boundary NOT detected with the selected method. "
        "Try switching to **auto** or adjust the image."
    )
else:
    meta = result["metadata"]
    timings = meta["timings"]

    # ── Metrics ──────────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Status", "Success ✅")
    col2.metric("Boundary", meta["boundary_method"])
    col3.metric("Output Size",
                f"{meta['output_size'][0]}×{meta['output_size'][1]}" if meta["output_size"] else "N/A")
    col4.metric("Total Time", f"{timings['total_ms']:.0f} ms")

    # ── Output image ─────────────────────────────────────────────────────────
    output = result["output"]
    if len(output.shape) == 2:
        output_rgb = cv2.cvtColor(output, cv2.COLOR_GRAY2RGB)
    else:
        output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

    st.subheader("Scanned Output")
    st.image(output_rgb, caption=f"Scanned ({enhancement} mode, {binarization} binarization)",
             use_column_width=True)

    # Download button
    pil_out = Image.fromarray(output_rgb)
    import io
    buf = io.BytesIO()
    pil_out.save(buf, format="JPEG", quality=95)
    st.download_button(
        label="Download scanned image",
        data=buf.getvalue(),
        file_name="scanned_output.jpg",
        mime="image/jpeg",
    )

    # ── Original with detected corners ───────────────────────────────────────
    st.subheader("Detected Document Corners")
    pipeline_obj = DocumentScannerPipeline()
    corners_vis = pipeline_obj.draw_corners(bgr_original, result["corners"])
    st.image(cv2.cvtColor(corners_vis, cv2.COLOR_BGR2RGB),
             caption="Detected 4 corners overlaid on original image",
             use_column_width=True)

    # ── Intermediate steps ───────────────────────────────────────────────────
    if show_intermediate and result.get("debug"):
        st.subheader("Intermediate Steps")
        debug = result["debug"]
        stage_cols = st.columns(len(debug))
        for col, (name, img) in zip(stage_cols, debug.items()):
            if img is not None:
                if len(img.shape) == 2:
                    display = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                else:
                    display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                col.image(display, caption=name, use_column_width=True)

# ── All-method comparison ─────────────────────────────────────────────────────
if compare_all_methods:
    st.markdown("---")
    st.subheader("Method Comparison (all combinations)")

    BOUNDARY_METHODS = ["contour", "hough_line"]
    BIN_METHODS = ["otsu", "adaptive", "clahe"]

    uploaded_file_bytes = img_bytes  # already read above

    tabs = st.tabs([f"Boundary: {m}" for m in BOUNDARY_METHODS])
    for tab, bm in zip(tabs, BOUNDARY_METHODS):
        with tab:
            bin_cols = st.columns(len(BIN_METHODS))
            for col, bm2 in zip(bin_cols, BIN_METHODS):
                with col:
                    st.caption(f"**Binarization: {bm2}**")
                    r = run_pipeline(uploaded_file_bytes, bm, bm2, enhancement)
                    if r["success"]:
                        out = r["output"]
                        if len(out.shape) == 2:
                            out = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
                        else:
                            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
                        st.image(out, use_column_width=True)
                        ms = r["metadata"]["timings"]["total_ms"]
                        st.caption(f"{ms:.0f} ms")
                    else:
                        st.error("Failed")

# ── Timing breakdown ──────────────────────────────────────────────────────────
if result["success"]:
    with st.expander("Timing breakdown"):
        timings_display = {
            "Preprocessing": timings.get("preprocessing_ms", 0),
            "Edge detection": timings.get("edge_detection_ms", 0),
            "Boundary detection": timings.get("boundary_ms", 0),
            "Perspective transform": timings.get("perspective_ms", 0),
            "Binarization": timings.get("binarization_ms", 0),
            "Enhancement": timings.get("enhancement_ms", 0),
        }
        for stage, ms in timings_display.items():
            st.write(f"**{stage}**: {ms:.1f} ms")
        st.write(f"**Total**: {timings.get('total_ms', 0):.1f} ms")
