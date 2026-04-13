# Automatic Document Scanner and Perspective Rectification

**Computer Vision Course Project – Project 2**

Hệ thống tự động phát hiện vùng tài liệu trong ảnh, hiệu chỉnh phối cảnh (perspective rectification), tăng cường độ tương phản và nhị phân hóa để tạo ra bản scan sạch, rõ nét.

---

## Cấu trúc thư mục

```
document-scanner-perspective-rectification/
├── claude.md                       ← project context
├── requirements.txt
├── README.md
├── configs/
│   └── default_config.yaml         ← tất cả tham số pipeline
├── src/                            ← thư viện lõi
│   ├── preprocessing.py
│   ├── edge_detection.py
│   ├── contour_detection.py        ← Phương pháp A: contour
│   ├── quadrilateral_detection.py  ← Phương pháp B: Hough lines
│   ├── corner_ordering.py
│   ├── perspective_transform.py
│   ├── binarization.py
│   ├── enhancement.py
│   ├── pipeline.py
│   └── evaluation.py
├── experiments/
│   ├── exp1_boundary_detection.py  ← So sánh: Contour vs Hough-line
│   ├── exp2_binarization.py        ← So sánh: Otsu vs Adaptive vs CLAHE
│   └── exp3_enhancement.py         ← So sánh: Grayscale vs Color
├── scripts/
│   ├── download_from_drive.py      ← Tải dataset từ Google Drive
│   ├── annotate_corners.py         ← Tool click 4 góc để tạo ground truth
│   ├── batch_process.py            ← Xử lý hàng loạt ảnh
│   └── evaluate_ocr.py             ← Đánh giá OCR trước/sau scan
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_pipeline_demo.ipynb
│   ├── 03_method_comparison.ipynb
│   └── 04_evaluation_results.ipynb
├── app/
│   └── demo.py                     ← Streamlit demo interface
└── data/
    ├── raw/train/ val/ test/
    ├── annotations/                ← JSON corner ground truth
    ├── processed/
    └── output/
```

---

## Cài đặt

```bash
# 1. Tạo virtual environment (khuyến nghị)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 2. Cài thư viện
pip install -r requirements.txt

# 3. Cài Tesseract OCR (cho evaluation)
# Windows: tải installer từ https://github.com/UB-Mannheim/tesseract/wiki
# Sau đó thêm vào PATH hoặc set trong evaluate_ocr.py
```

---

## Tải Dataset từ Google Drive

```bash
python scripts/download_from_drive.py
```

Dataset sẽ được tải về thư mục `data/raw/` và tự động chia train/val/test.

---

## Chú thích 4 góc (Ground Truth)

Dùng để tạo ground truth cho tập test (~30 ảnh):

```bash
python scripts/annotate_corners.py --input data/raw/test/ --output data/annotations/
```

- Click 4 góc tài liệu theo thứ tự: **Trên-Trái → Trên-Phải → Dưới-Phải → Dưới-Trái**
- Nhấn `Enter` để lưu, `r` để reset, `q` để bỏ qua ảnh hiện tại

---

## Chạy Pipeline (một ảnh)

```bash
# Dùng cấu hình mặc định
python -c "
from src.pipeline import DocumentScannerPipeline
import cv2

pipeline = DocumentScannerPipeline()
result = pipeline.process('data/raw/test/img001.jpg')
cv2.imwrite('data/output/img001_scanned.jpg', result['output'])
print(result['metadata'])
"
```

---

## Xử lý hàng loạt (Batch Processing)

```bash
python scripts/batch_process.py \
    --input data/raw/test/ \
    --output data/output/ \
    --boundary-method contour \
    --binarization adaptive \
    --enhancement color
```

Kết quả CSV được lưu tại `results/tables/batch_results.csv`.

---

## Chạy Thí Nghiệm So Sánh Phương Pháp

```bash
# Exp 1: So sánh boundary detection
python experiments/exp1_boundary_detection.py --input data/raw/test/ --annotations data/annotations/

# Exp 2: So sánh binarization
python experiments/exp2_binarization.py --input data/raw/test/

# Exp 3: So sánh enhancement
python experiments/exp3_enhancement.py --input data/raw/test/
```

Kết quả bảng và hình ảnh được lưu vào `results/`.

---

## Đánh giá OCR

```bash
python scripts/evaluate_ocr.py \
    --input data/raw/test/ \
    --output data/output/ \
    --annotations data/annotations/
```

---

## Demo Interface (Streamlit)

```bash
streamlit run app/demo.py
```

Mở trình duyệt tại `http://localhost:8501`:
- Upload ảnh → xem kết quả tất cả phương pháp side-by-side
- Tải về ảnh scan đã xử lý

---

## Jupyter Notebooks

```bash
jupyter notebook notebooks/
```

| Notebook | Nội dung |
|---|---|
| `01_data_exploration.ipynb` | Phân tích dataset, phân bố độ khó |
| `02_pipeline_demo.ipynb` | Demo từng bước pipeline với hình ảnh |
| `03_method_comparison.ipynb` | So sánh trực quan 3 nhóm phương pháp |
| `04_evaluation_results.ipynb` | Bảng kết quả định lượng, biểu đồ |

---

## Pipeline Chi Tiết

```
Ảnh gốc (BGR)
    │
    ▼ 1. Preprocessing
    │   - Resize về chiều dài tối đa 1200px (giữ tỉ lệ)
    │   - Gaussian blur nhẹ để giảm nhiễu
    │   - CLAHE tùy chọn để tăng contrast trước khi detect
    │
    ▼ 2. Edge Extraction (Canny)
    │   - Convert sang grayscale
    │   - Gaussian blur (kernel=5)
    │   - Canny với ngưỡng tự động (median × 0.33 / 1.33)
    │
    ▼ 3. Document Boundary Detection
    │   ┌── Method A: Canny + Largest Contour
    │   │   - Dilate edges
    │   │   - findContours → lọc theo diện tích
    │   │   - approxPolyDP → tìm quadrilateral lớn nhất
    │   │
    │   └── Method B: Hough Line Quadrilateral
    │       - HoughLinesP → lọc đường ngang/dọc
    │       - Gom nhóm đường → 4 đường biên
    │       - Tìm 4 điểm giao nhau
    │
    ▼ 4. Corner Ordering
    │   - Sắp xếp 4 góc: TL → TR → BR → BL
    │
    ▼ 5. Perspective Transform
    │   - Ước tính kích thước output (A4 ratio)
    │   - getPerspectiveTransform + warpPerspective
    │
    ▼ 6. Binarization / Enhancement
    │   ┌── Otsu thresholding
    │   ├── Adaptive threshold (Gaussian, block=11)
    │   └── CLAHE preprocessing + Otsu
    │
    │   ┌── Grayscale output
    │   └── Color-preserving scan
    │
    ▼ Output (scanned image)
```

---

## Phương pháp So sánh

### 1. Boundary Detection

| Tiêu chí | Method A: Canny+Contour | Method B: Hough Line |
|---|---|---|
| Nguyên lý | Tìm contour lớn nhất dạng tứ giác | Detect đường thẳng → tìm giao điểm |
| Ưu điểm | Nhanh, hoạt động tốt với nền đơn giản | Robust với document bị che khuất một phần |
| Nhược điểm | Thất bại khi nền phức tạp | Chậm hơn, có thể bị nhiều false lines |
| Metric | Corner IoU, Detection Rate | Corner IoU, Detection Rate |

### 2. Binarization

| Method | Nguyên lý | Phù hợp |
|---|---|---|
| Otsu | Ngưỡng toàn cục tối ưu | Ánh sáng đều, nền trắng |
| Adaptive (Gaussian) | Ngưỡng cục bộ theo block | Ánh sáng không đều, bóng đổ |
| CLAHE | Cân bằng histogram cục bộ trước Otsu | Document màu, low contrast |

### 3. Enhancement

| Mode | Kết quả |
|---|---|
| Grayscale | Ảnh xám + binarized → scan kiểu photocopy |
| Color-preserving | Giữ màu gốc + tăng contrast → scan màu tự nhiên |

---

## Đánh giá

| Metric | Công thức / Công cụ |
|---|---|
| Detection Rate | % ảnh phát hiện đúng 4 góc |
| Corner IoU | IoU(detected_quad, gt_quad) |
| OCR Accuracy | Word Error Rate với pytesseract |
| Runtime | ms/image (average over test set) |

---

## Lưu ý

- Không dùng YOLO hay deep detector (đã có nhóm khác dùng)
- Tất cả xử lý dùng classical CV: OpenCV, scikit-image
- Dataset tự thu thập, lưu trên Google Drive
- Ground truth 4 góc được annotate thủ công cho tập test
