# Study Focus & Drowsiness Detection (3-Project Architecture)

> 👉 **Dành cho các thành viên nhóm:** Đọc nhanh hướng dẫn phân công, quy tắc không xung đột code và cách chạy từng bước chi tiết tại **[TEAM_GUIDE.md](TEAM_GUIDE.md)**.

Hệ thống phát hiện buồn ngủ & hỗ trợ học sinh tập trung được tổ chức bài bản thành **3 Project độc lập nhưng liên kết chặt chẽ** theo đúng yêu cầu triển khai mô hình Học máy thực tế, đồng thời giữ nguyên kiến trúc **Plug-and-Play** cho nhóm **3 thành viên** huấn luyện song song 3 mô hình (**XGBoost**, **YOLO11n-cls**, **DDAMFN**) trên cùng bộ dữ liệu và tập kiểm thử công bằng.

## Nguồn dữ liệu & Tài nguyên
- **Dataset (Kaggle):** https://www.kaggle.com/code/vishnusaibodapati/deeplearning-project/input
- **Thư mục tài nguyên / mô hình (Google Drive):** https://drive.google.com/drive/folders/1Kmhyf-L97sdSukUPXvsGWGLhLCtaROqy?usp=sharing

---

## 1. Ánh xạ kiến trúc 3 Projects

| Thành phần | Thư mục | Vai trò | Công nghệ | Input → Output |
| :--- | :--- | :--- | :--- | :--- |
| **Project 1** | [`backend/`](backend/README.md) | **Triển khai mô hình (Backend — No UI)** | Python, FastAPI, Pydantic v2, Uvicorn | Input: Sample (Ảnh / JSON đặc trưng) → Output: JSON Data |
| **Project 2** | [`frontend/`](frontend/README.md) | **Tình huống sử dụng (Frontend with UI)** | HTML5, TailwindCSS, Vanilla JS (Hugging Face Space style + Real-Time Web App) | Giao tiếp 100% qua REST API & WebSocket của Project 1 |
| **Project 3** | [`notebooks/`](notebooks/README.md) | **Xây dựng mô hình (Jupyter Notebooks)** | Jupyter, MediaPipe, XGBoost, Ultralytics YOLO11, PyTorch (DDAMFN) | EDA → Tiền xử lý → Huấn luyện → Đánh giá → Xuất model & JSON report |

---

## 2. Cấu trúc thư mục dự án

```text
drowsiness_project/
├── backend/                           # [PROJECT 1] FastAPI REST API (No UI — Input: Sample -> Output: JSON)
│   ├── main.py                        # Entrypoint FastAPI, lifespan, CORS, OpenAPI /docs & /redoc
│   ├── schemas.py                     # Pydantic v2 Request/Response schemas
│   ├── dependencies.py                # Dependency Injection (get_model_service)
│   ├── model_service.py               # Plug-and-Play ModelManager + MediaPipe FaceProcessor
│   ├── routers/
│   │   ├── health.py                  # GET /, GET /health
│   │   ├── models.py                  # GET /api/v1/models, POST /api/v1/models/reload, GET /api/v1/reports
│   │   ├── predict.py                 # POST /api/v1/predict/image, /image-base64, /features, /compare
│   │   └── realtime.py                # WS /ws/detect (streaming cho chế độ Webcam Real-Time)
│   └── README.md
│
├── frontend/                          # [PROJECT 2] Frontend Demo UI độc lập (Hugging Face Space + Study Focus)
│   ├── index.html                     # Giao diện 3 Tab tương tác gọi REST API & WebSocket
│   ├── static/
│   │   ├── config.js                  # Quản lý API Base URL, /health, đồng bộ Model Catalog
│   │   ├── api_demo.js                # Tab 1 (Image REST API & Compare 3 Models) + Tab 2 (Feature Simulator)
│   │   └── realtime_focus.js          # Tab 3 (Webcam Real-Time + Pomodoro + Cảnh báo đa lớp + Dashboard)
│   ├── serve.py                       # Static HTTP Server độc lập tại http://127.0.0.1:3000
│   └── README.md
│
├── notebooks/                         # [PROJECT 3] Jupyter Notebooks chuẩn cấu trúc dự án Học máy
│   ├── 00_eda_data_exploration.ipynb  # EDA: Khám phá dữ liệu, phân phối lớp, KDE EAR/MAR/Pitch, tương quan
│   ├── 01_prepare_data.ipynb          # Tải Kagglehub, chia splits.csv cố định, xuất đồng bộ 3 nhánh dữ liệu
│   ├── 02_train_member1_xgb.ipynb     # [TV1] Huấn luyện & đánh giá XGBoost
│   ├── 03_train_member2_yolo.ipynb    # [TV2] Huấn luyện & đánh giá YOLO11n-cls
│   ├── 04_train_ddamfn.ipynb  # [TV3] Huấn luyện & đánh giá DDAMFN (PyTorch)
│   ├── 05_compare_results.ipynb       # So sánh công bằng Accuracy, F1, Recall, Latency/FPS từ reports/*.json
│   ├── 06_test_rest_api.ipynb         # Kiểm thử End-to-End gọi trực tiếp REST API Project 1 từ Notebook
│   └── README.md
│
├── src/                               # Thư viện lõi tách riêng theo từng mô hình
│   ├── config.py                      # Đường dẫn chuẩn, kích thước ảnh, ngưỡng cảnh báo
│   ├── data_loader.py                 # load_tabular(), get_image_paths(), AlignedFaceDataset
│   ├── utils.py                       # save_report(), biểu đồ Confusion Matrix & Learning Curve
│   ├── preprocessing/                 # Tiền xử lý tách riêng cho 3 mô hình
│   │   ├── face_mesh.py               # MediaPipe Face Mesh trích 468 landmarks dùng chung
│   │   ├── tabular_preprocessor.py    # [Model 1 — XGBoost] 7 đặc trưng EAR/MAR/Head Pose + visualize()
│   │   ├── yolo_preprocessor.py       # [Model 2 — YOLO11n-cls] Crop khung vuông RGB 224x224 + aug demo
│   │   └── ddamfn_preprocessor.py     # [Model 3 — DDAMFN] 5 điểm ArcFace + warpAffine 112x112 + tensor demo
│   ├── training/                      # Thuật toán huấn luyện tách riêng cho 3 mô hình
│   │   ├── prepare_dataset.py         # Tải dataset, chia splits.csv & chạy 3 preprocessor riêng
│   │   ├── train_xgb.py               # [Model 1] Huấn luyện & đánh giá XGBoost
│   │   ├── train_yolo.py              # [Model 2] Huấn luyện & đánh giá YOLO11n-cls
│   │   └── train_ddamfn.py            # [Model 3] Huấn luyện & đánh giá DDAMFN (PyTorch)
│   └── models/                        # BaseDrowsinessModel + 3 Wrapper (XGB, YOLO, DDAMFN)
│
├── tests/
│   └── test_backend_api.py            # Kiểm thử tự động toàn bộ REST API Project 1
├── data/                              # Dữ liệu (splits.csv, tabular/, images_rgb/, images_aligned/)
├── saved_models/                      # File trọng số xuất ra sau huấn luyện (.joblib, .pt)
├── reports/                           # Báo cáo đánh giá JSON xuất ra sau huấn luyện
├── web/                               # Entrypoint tương thích ngược (gộp API + UI trên cùng 1 cổng nếu cần)
└── requirements.txt
```

---

## 3. Cài đặt môi trường

Khuyến nghị Python **3.10 – 3.12**:

```bash
cd drowsiness_project

# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt thư viện
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý GPU (NVIDIA CUDA):** Nếu huấn luyện YOLO11n-cls hoặc DDAMFN trên GPU cục bộ, hãy cài phiên bản `torch` và `torchvision` tương ứng bản CUDA tại https://pytorch.org/get-started/locally/ trước khi chạy `pip install -r requirements.txt`.

---

## 4. Hướng dẫn chạy từng Project

### Project 3 — Xây dựng & Huấn luyện mô hình (Jupyter Notebooks)
Khởi động Jupyter tại thư mục gốc:
```bash
jupyter lab
```
Chạy tuần tự trong thư mục `notebooks/`:
1. `01_prepare_data.ipynb` → Tải Driver Drowsiness Dataset, tạo `data/splits.csv` cố định (`70/15/15`) và xuất đồng bộ 3 nhánh dữ liệu.
2. `00_eda_data_exploration.ipynb` → Phân tích khám phá dữ liệu (EDA), kiểm tra phân bố lớp và tương quan `EAR/MAR/Head Pose`.
3. 3 thành viên huấn luyện song song độc lập:
   - **TV1:** `02_train_member1_xgb.ipynb` → `saved_models/member1_xgb.joblib` + `reports/member1_xgboost_report.json`
   - **TV2:** `03_train_member2_yolo.ipynb` → `saved_models/member2_yolo.pt` + `reports/member2_yolo11n_report.json`
   - **TV3:** `04_train_ddamfn.ipynb` → `saved_models/member3_ddamfn.pt` + `reports/member3_ddamfn_report.json`
4. `05_compare_results.ipynb` → Tổng hợp và đối chiếu chất lượng & tốc độ 3 mô hình.
5. `06_test_rest_api.ipynb` → Kiểm thử gọi REST API (Project 1) trực tiếp từ Notebook.

---

### Project 1 — Chạy Backend REST API (No UI)
Mở Terminal 1 tại `drowsiness_project/`:
```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
- **API Root (JSON):** http://127.0.0.1:8000/
- **Swagger UI (OpenAPI):** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

Các endpoint REST chính:
- `GET /api/v1/models` & `POST /api/v1/models/reload` — Danh mục & nạp nóng 3 mô hình
- `GET /api/v1/reports` — Đọc các báo cáo đánh giá từ `reports/*.json`
- `POST /api/v1/predict/image` — Upload file ảnh mẫu → JSON kết quả
- `POST /api/v1/predict/image-base64` — Gửi ảnh Base64 → JSON kết quả
- `POST /api/v1/predict/features` — Gửi mẫu bảng 7 đặc trưng (`EAR/MAR/Pitch/Yaw/Roll`) → JSON kết quả
- `POST /api/v1/predict/compare` — Upload 1 ảnh mẫu → So sánh cả 3 mô hình trả về JSON
- `WS /ws/detect` — WebSocket real-time cho chế độ giám sát Webcam

---

### Project 2 — Chạy Frontend Demo UI (Tách biệt Backend)
Mở Terminal 2 tại `drowsiness_project/`:
```bash
python frontend/serve.py --port 3000
```
Mở trình duyệt truy cập: **http://127.0.0.1:3000**

Giao diện gồm 3 Tab tương tác hoàn toàn thông qua API của Project 1:
- **Tab 1 — Image Demo (REST API):** Upload hoặc chụp ảnh mẫu, chọn 1 mô hình hoặc so sánh 3 mô hình, xem Bounding Box, thanh xác suất kiểu Hugging Face Space, Raw JSON Output và bảng Benchmark.
- **Tab 2 — Feature Simulator (Tabular API):** Kéo thanh trượt 7 đặc trưng hình học hoặc bấm 4 kịch bản mẫu để gọi `POST /api/v1/predict/features` và quan sát Request/Response JSON tức thì.
- **Tab 3 — Study Focus Real-Time:** Giám sát Webcam real-time + Pomodoro + Live Stats + Chuông đánh thức Web Audio API + Browser Notification + Focus Dashboard.

> **Ghi chú:** Ngay cả khi chưa kịp huấn luyện xong file trọng số trong `saved_models/`, Project 1 và Project 2 vẫn chạy an toàn không crash (REST API hỗ trợ chế độ ước lượng tham khảo `heuristic_ear_mar_fallback` có gắn cờ rõ ràng, và tự động chuyển sang `ml_model` ngay khi bạn bỏ file trọng số vào `saved_models/` và bấm **Reload Models**).

---

## 5. Chạy kiểm thử tự động cho Backend API
```bash
python -m unittest discover -s tests -v
```
