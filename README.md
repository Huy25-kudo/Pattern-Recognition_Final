# Study Focus & Drowsiness Detection

Hệ thống phát hiện buồn ngủ & hỗ trợ tập trung học tập tổ chức theo kiến trúc **3 Project độc lập**, huấn luyện và đối chiếu công bằng 3 mô hình (**XGBoost**, **YOLO11n-cls**, **DDAMFN**) trên cùng tập chia **Subject-Disjoint** (`70/15/15`, không rò rỉ theo người).

> Hướng dẫn làm việc nhóm chi tiết: [TEAM_GUIDE.md](TEAM_GUIDE.md)

## Tài nguyên & Báo cáo
- **Mã nguồn (GitHub):** https://github.com/Huy25-kudo/Pattern-Recognition_Final
- **Dataset (Kaggle):** https://www.kaggle.com/code/vishnusaibodapati/deeplearning-project/input
- **Mô hình (Google Drive):** https://drive.google.com/drive/folders/1Kmhyf-L97sdSukUPXvsGWGLhLCtaROqy?usp=sharing
- **Slide thuyết trình (Canva):** https://canva.link/0hn2im0rmfr4f2z
- **Báo cáo:** `docs/Bao_cao_Phan_tich_va_Nhan_dang_mau.pdf` (và bản `.docx`)

## 1. Kiến trúc 3 Projects

| Project | Thư mục | Vai trò | Công nghệ chính |
| :--- | :--- | :--- | :--- |
| **Project 1** | [`backend/`](backend/README.md) | **Backend REST API (No UI)** — Input: sample → Output: JSON | Python, FastAPI, Pydantic v2, Uvicorn |
| **Project 2** | [`frontend/`](frontend/README.md) | **Frontend Demo UI** — Tương tác người dùng qua API Project 1 | HTML5, TailwindCSS, Vanilla JS (3 Tabs) |
| **Project 3** | [`notebooks/`](notebooks/README.md) | **Xây dựng mô hình (Jupyter)** — EDA, tiền xử lý, train & đánh giá | Jupyter, MediaPipe, XGBoost, YOLO11, PyTorch |

## 2. Cấu trúc thư mục

```text
Pattern-Recognition_Final/
├── backend/                              # [Project 1] FastAPI REST API (No UI — Sample -> JSON)
│   ├── main.py                           # Entrypoint FastAPI, lifespan, CORS, Swagger /docs
│   ├── schemas.py                        # Pydantic v2 Request / Response schemas
│   ├── dependencies.py                   # Dependency Injection (get_model_service)
│   ├── model_service.py                  # ModelManager (Plug-and-Play) + MediaPipe FaceProcessor
│   ├── routers/
│   │   ├── health.py                     # GET /, GET /health
│   │   ├── models.py                     # GET /api/v1/models, POST /reload, GET /reports
│   │   ├── predict.py                    # POST /api/v1/predict/image, /image-base64, /features, /compare
│   │   └── realtime.py                   # WS /ws/detect (streaming Webcam real-time)
│   └── README.md
│
├── frontend/                             # [Project 2] Frontend Demo UI độc lập (3 Tabs)
│   ├── index.html                        # Giao diện Image Demo, Feature Simulator & Study Focus
│   ├── serve.py                          # Static HTTP Server tại http://127.0.0.1:3000
│   ├── static/
│   │   ├── config.js                     # Cấu hình API Base URL, /health, đồng bộ Model Catalog
│   │   ├── api_demo.js                   # Tab 1 (Image REST API / Compare) & Tab 2 (Feature Simulator)
│   │   └── realtime_focus.js             # Tab 3 (Webcam Real-Time + Pomodoro + Cảnh báo + Dashboard)
│   └── README.md
│
├── notebooks/                            # [Project 3] Jupyter Notebooks xây dựng & đánh giá mô hình
│   ├── 00_eda_data_exploration.ipynb     # EDA: phân phối lớp, KDE EAR/MAR/Pitch, tương quan
│   ├── 01_prepare_data.ipynb             # Tải DDD, chia Subject-Disjoint 70/15/15 & tiền xử lý 3 nhánh
│   ├── 02_train_xgb.ipynb                # Huấn luyện & đánh giá XGBoost (Tabular)
│   ├── 03_train_yolo.ipynb               # Huấn luyện & đánh giá YOLO11n-cls (4-Grid 224x224)
│   ├── 04_train_ddamfn.ipynb             # Huấn luyện & đánh giá DDAMFN (Aligned Face 112x112)
│   ├── 05_compare_results.ipynb          # So sánh công bằng Accuracy, F1, Recall, ROC-AUC, Latency
│   ├── 06_test_rest_api.ipynb            # Kiểm thử End-to-End gọi trực tiếp REST API Project 1
│   └── README.md
│
├── src/                                  # Thư viện lõi dùng chung cho toàn dự án
│   ├── config.py                         # Đường dẫn chuẩn, seed, kích thước ảnh, ngưỡng cảnh báo
│   ├── data_loader.py                    # load_tabular(), get_image_paths(), AlignedFaceDataset
│   ├── utils.py                          # set_seed(), save_report(), hàm vẽ biểu đồ đánh giá
│   ├── preprocessing/                    # Tiền xử lý tách riêng theo từng mô hình
│   │   ├── face_mesh.py                  # Trích xuất 468 landmarks khuôn mặt (MediaPipe)
│   │   ├── tabular_preprocessor.py       # 7 đặc trưng hình học EAR/MAR/Head Pose (XGBoost)
│   │   ├── yolo_preprocessor.py          # YuNet + Roll Alignment + Eye-Mouth 4-Grid 224x224 (YOLO11)
│   │   └── ddamfn_preprocessor.py        # 5 điểm mốc ArcFace + warpAffine 112x112 (DDAMFN)
│   ├── training/                         # Pipeline chuẩn bị dữ liệu, huấn luyện & benchmark
│   │   ├── prepare_dataset.py            # Chia splits.csv Subject-Disjoint & xuất 3 bộ dữ liệu
│   │   ├── train_xgb.py                  # Huấn luyện XGBoost
│   │   ├── train_yolo.py                 # Huấn luyện YOLO11n-cls chống shortcut
│   │   ├── train_ddamfn.py               # Fine-tune DDAMFN++ (PyTorch)
│   │   └── benchmark_e2e.py              # Đo độ trễ End-to-End (tiền xử lý + suy luận)
│   └── models/                           # Interface chung & Wrapper cho 3 mô hình
│       ├── base_model.py                 # BaseDrowsinessModel
│       ├── xgb_wrapper.py                # Wrapper XGBoost
│       ├── yolo_wrapper.py               # Wrapper YOLO11n-cls
│       ├── ddamfn_arch.py                # Kiến trúc mạng DDAMFN++ (MixedFeatureNet + DDA)
│       └── ddamfn_wrapper.py             # Wrapper DDAMFN
│
├── tests/
│   └── test_backend_api.py               # Kiểm thử tự động toàn bộ REST API Project 1
├── data/                                 # Dữ liệu sau chuẩn bị (splits.csv, tabular/, images_rgb/, images_aligned/)
├── saved_models/                         # Trọng số xuất ra (member1_xgb.joblib, member2_yolo.pt, member3_ddamfn.pt)
├── reports/                              # Báo cáo JSON (reports/*.json), benchmarks/ & yolo_plots/
├── docs/                                 # Báo cáo Word (.docx) & PDF (.pdf)
├── web/                                  # Entrypoint gộp API + UI tương thích ngược (app.py)
├── TEAM_GUIDE.md                         # Hướng dẫn phân công & quy trình nhóm
└── requirements.txt                      # Danh sách thư viện Python
```

## 3. Cài đặt môi trường

Yêu cầu Python **3.10 – 3.12**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

> Nếu huấn luyện YOLO11 / DDAMFN bằng GPU NVIDIA, cài `torch` & `torchvision` bản CUDA tại https://pytorch.org/get-started/locally/ trước khi cài `requirements.txt`.

## 4. Chạy nhanh từng Project

Đứng tại thư mục gốc của dự án:

- **Project 1 — Backend REST API (Terminal 1):**
  ```bash
  uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
  ```
  Truy cập Swagger UI tại `http://127.0.0.1:8000/docs` (chi tiết endpoints xem [`backend/README.md`](backend/README.md)).

- **Project 2 — Frontend Demo UI (Terminal 2):**
  ```bash
  python frontend/serve.py --port 3000
  ```
  Truy cập `http://127.0.0.1:3000` (chi tiết 3 tab xem [`frontend/README.md`](frontend/README.md)).

- **Project 3 — Jupyter Notebooks:**
  ```bash
  jupyter lab
  ```
  Chạy theo thứ tự `01_prepare_data.ipynb` → `00_eda_data_exploration.ipynb` → `02_train_xgb.ipynb` / `03_train_yolo.ipynb` / `04_train_ddamfn.ipynb` → `05_compare_results.ipynb` → `06_test_rest_api.ipynb` (chi tiết xem [`notebooks/README.md`](notebooks/README.md)).

- **Kiểm thử tự động Backend API:**
  ```bash
  python -m unittest discover -s tests -v
  ```

> **Ghi chú:** Tải các file trọng số `.pt` từ Google Drive bỏ vào `saved_models/` để chạy đầy đủ 3 mô hình. Nếu thiếu trọng số, API vẫn tự fallback sang ước lượng hình học `heuristic_ear_mar_fallback` và tự nạp lại khi gọi `POST /api/v1/models/reload`.
