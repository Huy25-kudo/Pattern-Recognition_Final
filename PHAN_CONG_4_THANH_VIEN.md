# BẢNG PHÂN CÔNG CÔNG VIỆC CHI TIẾT — NHÓM 4 THÀNH VIÊN

**Đề tài:** Study Focus & Drowsiness Detection (Hệ thống phát hiện buồn ngủ & hỗ trợ tập trung)  
**Kiến trúc triển khai:** 3 Projects độc lập — **Project 1** (Backend FastAPI REST API), **Project 2** (Frontend Demo UI), **Project 3** (Jupyter Notebooks & 3 mô hình ML/DL: XGBoost, YOLO11n-cls, DDAMFN).

---

## 1. Tổng quan phân bổ khối lượng (Cân bằng 4 thành viên)

| Thành viên | Vai trò chính | Độ nặng phần cứng | Phụ trách kỹ thuật & Sản phẩm chính | Đầu ra bàn giao |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** | Deep Learning Lead (**DDAMFN**) | Cao (nên có GPU / Colab) | Tiền xử lý căn chỉnh 5 điểm + Huấn luyện `DDAMFN` (PyTorch) + Tổng hợp so sánh 3 mô hình (`05_compare_results.ipynb`) | `saved_models/member3_ddamfn.pt`, `reports/member3_ddamfn_report.json`, bảng/biểu đồ so sánh 3 model |
| **TV2** | CV & Backend Lead (**YOLO11n-cls** + **Project 1 API**) | Trung bình–Cao (nên có GPU / Colab) | Tiền xử lý crop RGB 224×224 + Huấn luyện `YOLO11n-cls` + Xây dựng/kiểm thử **Backend REST API** (`backend/`, Swagger `/docs`, unit tests) | `saved_models/member2_yolo.pt`, `reports/member2_yolo11n_report.json`, bộ test API & mẫu JSON |
| **TV3** | Data & Frontend Lead (**XGBoost** + **Data/EDA** + **Project 2 UI**) | Nhẹ (chạy mượt trên CPU) | Chạy Bước 0 chuẩn bị đồng bộ `data/` cho cả nhóm + EDA + Huấn luyện `XGBoost` + **Frontend Demo UI** (`frontend/`) | Thư mục `data/` dùng chung, `saved_models/member1_xgb.joblib`, `reports/member1_xgboost_report.json`, giao diện demo 3 tab |
| **TV4** | Báo cáo, Slide & QA Demo (**Report + PowerPoint**) | Không cần GPU | Viết **Báo cáo đầy đủ** (Word/PDF) + Thiết kế **PowerPoint thuyết trình** + Test chéo luồng Demo người dùng & điều phối tiến độ gom tư liệu | File Báo cáo hoàn chỉnh, File PowerPoint (12–15 slide), kịch bản thuyết trình & bộ ảnh/video demo |

---

## 2. Chi tiết công việc từng thành viên

### 🔴 Thành viên 1 — Mô hình DDAMFN (Model khó nhất) & Đối chiếu kết quả
- **File phụ trách:**
  - `src/preprocessing/ddamfn_preprocessor.py`
  - `src/models/ddamfn_arch.py`, `src/models/ddamfn_wrapper.py`
  - `src/training/train_ddamfn.py`
  - `notebooks/04_train_member3_ddamfn.ipynb`, `notebooks/05_compare_results.ipynb`
- **Công việc chi tiết:**
  1. Nhận thư mục `data/` từ TV3 (dùng `data/images_aligned/` và `data/samples_raw/`).
  2. Chạy `04_train_member3_ddamfn.ipynb`: kiểm tra phần minh họa **Ảnh gốc → 5 điểm mốc ArcFace → Ảnh `warpAffine` 112×112 → Tensor tăng cường `(3, 112, 112)`**.
  3. Thử nghiệm & tinh chỉnh siêu tham số (`epochs`, `learning_rate`, `num_head`, `dropout`, `att_loss_weight`) để tối ưu `F1-Score` và `Recall` trên tập `val/test`.
  4. Xuất trọng số `saved_models/member3_ddamfn.pt` và báo cáo `reports/member3_ddamfn_report.json`.
  5. Khi TV2 và TV3 nộp đủ file JSON vào `reports/`, chạy `05_compare_results.ipynb` để sinh bảng tổng hợp, biểu đồ `Accuracy / Precision / Recall / F1`, biểu đồ `Latency vs FPS` và 3 Confusion Matrix.
- **Tư liệu gửi cho TV4 (làm Báo cáo & Slide):**
  - Hình minh họa căn chỉnh 5 điểm + Tensor huấn luyện DDAMFN.
  - Learning Curve, Confusion Matrix của DDAMFN.
  - Toàn bộ bảng số liệu & biểu đồ so sánh 3 mô hình từ Notebook `05`.
  - Đoạn giải thích ngắn về kiến trúc `DDAMFN` (MixedFaceNet + Multi-Head Attention + `AttentionLoss`).

---

### 🔸 Thành viên 2 — Mô hình YOLO11n-cls & Project 1 (Backend FastAPI REST API)
- **File phụ trách:**
  - `src/preprocessing/yolo_preprocessor.py`
  - `src/models/yolo_wrapper.py`
  - `src/training/train_yolo.py`
  - `notebooks/03_train_member2_yolo.ipynb`, `notebooks/06_test_rest_api.ipynb`
  - `backend/` (toàn bộ FastAPI REST API) và `tests/test_backend_api.py`
- **Công việc chi tiết:**
  1. Nhận thư mục `data/` từ TV3 (dùng `data/images_rgb/` và `data/samples_raw/`).
  2. Chạy `03_train_member2_yolo.ipynb`: kiểm tra minh họa **Ảnh gốc → Khung crop (+20% margin) → Ảnh RGB 224×224 → 4 ảnh Augmentation khi train**.
  3. Tinh chỉnh siêu tham số `YOLO_CONFIG` (`epochs`, `batch_size`, `learning_rate`, hoặc so sánh `yolo11n-cls.pt` / `yolo11s-cls.pt`) và xuất `saved_models/member2_yolo.pt` + `reports/member2_yolo11n_report.json`.
  4. Kiểm thử hoàn chỉnh **Project 1 — Backend REST API**:
     - Chạy `python -m unittest discover -s tests -v`.
     - Khởi chạy `uvicorn backend.main:app --reload --port 8000` và kiểm tra toàn bộ endpoint trên Swagger UI (`/docs`): `/health`, `/api/v1/models`, `/api/v1/predict/image`, `/api/v1/predict/features`, `/api/v1/predict/compare`.
     - Chạy `notebooks/06_test_rest_api.ipynb` sau khi đã gom đủ 3 file model vào `saved_models/`.
- **Tư liệu gửi cho TV4 (làm Báo cáo & Slide):**
  - Hình minh họa pipeline crop 224×224 + Augmentation, Learning Curve, Confusion Matrix & ảnh dự đoán mẫu của YOLO11n-cls.
  - Danh sách REST API endpoints, ảnh chụp Swagger UI (`/docs`) và 1 ví dụ Input Sample → Output JSON đẹp mắt.

---

### 🔹 Thành viên 3 — Chuẩn bị Dữ liệu, EDA, Mô hình XGBoost & Project 2 (Frontend UI)
- **File phụ trách:**
  - `src/training/prepare_dataset.py`, `src/preprocessing/tabular_preprocessor.py`, `src/training/train_xgb.py`
  - `src/models/xgb_wrapper.py`
  - `notebooks/00_eda_data_exploration.ipynb`, `notebooks/01_prepare_data.ipynb`, `notebooks/02_train_member1_xgb.ipynb`
  - `frontend/` (giao diện Demo Space 3 tab)
- **Công việc chi tiết:**
  1. **Ưu tiên chạy trước tiên (Bước 0):** Chạy `01_prepare_data.ipynb` để tải Driver Drowsiness Dataset, tạo `data/splits.csv` cố định và xuất đồng bộ 3 bộ dữ liệu + `data/samples_raw/`. Nén thư mục `data/` gửi ngay cho TV1 và TV2.
  2. Chạy `00_eda_data_exploration.ipynb` để phân tích phân bố lớp, thống kê mô tả, KDE của `EAR/MAR/Pitch` và ma trận tương quan.
  3. Chạy & tinh chỉnh `02_train_member1_xgb.ipynb` (`StandardScaler + XGBClassifier`) để xuất `saved_models/member1_xgb.joblib` + `reports/member1_xgboost_report.json`.
  4. Phụ trách **Project 2 — Frontend UI** (`python frontend/serve.py --port 3000`): kiểm tra giao diện 3 tab (*Phân tích ảnh*, *Webcam trực tiếp*, *Mô phỏng chỉ số*) kết nối mượt với Backend Project 1 sau khi đủ 3/3 model.
- **Tư liệu gửi cho TV4 (làm Báo cáo & Slide):**
  - Số liệu tổng quan dataset (tổng ảnh gốc, ảnh hợp lệ sau lọc MediaPipe, tỷ lệ train/val/test) và các biểu đồ từ `00_eda` + hình đối chiếu 4 cột từ `01_prepare_data`.
  - Hình vẽ landmark EAR/MAR/PnP, bảng vector chuẩn hóa, Feature Importance & Confusion Matrix của XGBoost.
  - Ảnh chụp màn hình (và 1 clip ngắn 20–30 giây nếu cần) demo 3 tab của Frontend UI.

---

### 🟣 Thành viên 4 — Viết Báo cáo, Thiết kế PowerPoint & Điều phối QA Demo
- **Vai trò:** Chịu trách nhiệm chính về **chất lượng học thuật của Báo cáo**, **tính trực quan của Slide thuyết trình**, theo sát deadline gom hình/số liệu từ TV1–TV3 và đóng vai trò người kiểm thử cuối (QA) trước buổi bảo vệ.
- **Công việc chi tiết:**

#### A. Viết Báo cáo Word / PDF (Gợi ý cấu trúc chuẩn 6 chương)
1. **Chương 1 — Tổng quan & Đặt vấn đề:**
   - Bối cảnh ứng dụng (cảnh báo buồn ngủ khi học tập / lái xe), mục tiêu hệ thống, bài toán phân loại nhị phân (`0 = Tỉnh táo`, `1 = Buồn ngủ`).
2. **Chương 2 — Dữ liệu & Tiền xử lý đồng bộ (Project 3):**
   - Mô tả bộ dữ liệu *Driver Drowsiness Dataset (DDD)*, chiến lược chia tập cố định `70/15/15` (`splits.csv`) chống rò rỉ dữ liệu & đảm bảo so sánh công bằng.
   - Đưa hình đối chiếu 4 cột từ `01_prepare_data` & biểu đồ EDA từ `00_eda` (phân bố lớp, KDE `EAR/MAR/Pitch`, correlation heatmap).
   - Trình bày 3 nhánh tiền xử lý tách biệt (MediaPipe 468 landmarks → 7 đặc trưng hình học / Crop RGB 224×224 / Căn chỉnh 5 điểm ArcFace 112×112).
3. **Chương 3 — Phương pháp & Xây dựng 3 mô hình (Project 3):**
   - **Model 1 (XGBoost):** Công thức EAR, MAR, Head Pose (PnP), Pipeline `StandardScaler + XGBClassifier`, Feature Importance.
   - **Model 2 (YOLO11n-cls):** Transfer learning phân loại ảnh khuôn mặt 224×224, kỹ thuật Data Augmentation khi train.
   - **Model 3 (DDAMFN):** Kiến trúc MixedFaceNet + Multi-Head Attention + hàm mất mát kết hợp `CrossEntropy + AttentionLoss`, căn chỉnh 5 điểm `warpAffine`.
4. **Chương 4 — Thiết kế & Triển khai hệ thống (Project 1 & Project 2):**
   - Sơ đồ kiến trúc tách biệt: **Project 3 (Notebooks/Models)** → `saved_models/` → **Project 1 (FastAPI REST API — No UI)** → HTTP JSON / WebSocket → **Project 2 (Frontend Demo Space UI)**.
   - Bảng mô tả các REST API endpoint, ví dụ Request Sample → Response JSON, kiến trúc Plug-and-Play (nạp nóng model, chống crash).
   - Giới thiệu 3 chế độ tương tác trên Frontend UI (Phân tích ảnh + so sánh 3 model, Webcam real-time + Pomodoro, Mô phỏng chỉ số).
5. **Chương 5 — Thực nghiệm, Đánh giá & So sánh:**
   - Bảng tổng hợp `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `Latency (ms)`, `FPS`, `Model Size (MB)` từ `05_compare_results.ipynb`.
   - So sánh 3 Confusion Matrix, phân tích ưu/nhược điểm từng mô hình (tốc độ siêu nhanh của XGBoost vs độ chính xác của YOLO11n-cls & DDAMFN), giải thích ý nghĩa chỉ số **Recall** trong bài toán cảnh báo buồn ngủ (bỏ sót lúc ngủ gật nguy hiểm hơn báo nhầm).
6. **Chương 6 — Kết luận, Hạn chế & Hướng phát triển:**
   - Tổng kết kết quả đạt được, hạn chế (ánh sáng yếu, đeo kính râm, góc nghiêng quá lớn) và hướng cải tiến (mô hình chuỗi thời gian LSTM/Temporal, tối ưu ONNX/TensorRT).

#### B. Thiết kế PowerPoint thuyết trình (Gợi ý 14 Slide gọn, đẹp, ít chữ)
- **Slide 1:** Tiêu đề đề tài, tên nhóm 4 thành viên, giảng viên hướng dẫn.
- **Slide 2:** Đặt vấn đề & Mục tiêu hệ thống (vì sao cần phát hiện buồn ngủ real-time).
- **Slide 3:** Kiến trúc tổng thể **3 Projects** (Notebooks → FastAPI REST API → Frontend Demo UI).
- **Slide 4:** Dữ liệu & EDA (quy mô dataset, chia tập 70/15/15, phân bố `EAR/MAR/Pitch`).
- **Slide 5:** Minh họa 3 nhánh tiền xử lý từ 1 ảnh gốc (dùng hình 4 cột của `01_prepare_data`).
- **Slide 6:** Mô hình 1 — **XGBoost** (Ảnh vẽ landmark EAR/MAR/PnP + Feature Importance + ưu điểm tốc độ).
- **Slide 7:** Mô hình 2 — **YOLO11n-cls** (Ảnh crop 224×224 + Augmentation + Learning Curve).
- **Slide 8:** Mô hình 3 — **DDAMFN** (Căn chỉnh 5 điểm ArcFace 112×112 + Tensor huấn luyện + Learning Curve).
- **Slide 9:** Bảng & Biểu đồ so sánh 3 mô hình (F1, Recall, Accuracy vs Latency/FPS).
- **Slide 10:** Đối chiếu 3 Confusion Matrix & Phân tích chọn mô hình triển khai.
- **Slide 11:** **Project 1 — FastAPI REST API (No UI):** Bảng endpoints, Swagger `/docs`, minh họa Input Sample → Output JSON.
- **Slide 12:** **Project 2 — Frontend Demo UI:** Ảnh chụp 3 chế độ tương tác (Image Demo, Webcam + Pomodoro, Feature Simulator).
- **Slide 13:** **LIVE DEMO** (hoặc video backup nếu mạng/webcam gặp sự cố).
- **Slide 14:** Kết luận, phân công đóng góp của 4 thành viên & Q&A.

#### C. Kiểm thử chéo (QA) & Điều phối thuyết trình
- Tự chạy kiểm tra lại Project 1 (`:8000`) & Project 2 (`:3000`) với đủ 3 model, chuẩn bị sẵn 3–4 ảnh mẫu rõ nét (tỉnh táo, nhắm mắt, ngáp) để bấm demo không bị lúng túng.
- Chuẩn bị bộ câu hỏi phản biện dự kiến (VD: *Tại sao dùng cả 3 mô hình? Khác biệt giữa crop 224×224 và align 112×112? Tại sao tách Backend và Frontend? Xử lý chống training-serving skew thế nào?*).

---

## 3. Lộ trình phối hợp theo 4 mốc (Timeline gợi ý)

| Giai đoạn | Công việc chính | Người thực hiện | Điểm bàn giao (Checkpoint) |
| :--- | :--- | :--- | :--- |
| **Giai đoạn 1 — Khởi động & Dữ liệu** | Cài môi trường; chạy `01_prepare_data.ipynb` & `00_eda`; TV4 lập khung dàn ý Báo cáo & template Slide | TV3 (chính), TV4 (khung tài liệu), TV1 & TV2 (cài môi trường) | Link tải thư mục `data/` dùng chung + dàn ý Báo cáo/Slide |
| **Giai đoạn 2 — Huấn luyện song song** | Train độc lập 3 mô hình (`DDAMFN`, `YOLO11n-cls`, `XGBoost`); TV4 viết sẵn Chương 1, 2, 3, 4 (lý thuyết & kiến trúc) | TV1, TV2, TV3 (song song), TV4 (viết nháp báo cáo) | 3 file `.pt/.joblib` trong `saved_models/` + 3 file `.json` trong `reports/` |
| **Giai đoạn 3 — Ghép hệ thống & So sánh** | Chạy `05_compare_results.ipynb`, `06_test_rest_api.ipynb`; tích hợp đủ 3/3 model vào Project 1 & Project 2; gửi toàn bộ hình/số liệu cho TV4 | TV1 (Notebook 05), TV2 (API), TV3 (UI), TV4 (nhận tư liệu & QA) | Hệ thống chạy đủ `API Online (3/3)` + đủ biểu đồ/ảnh chụp |
| **Giai đoạn 4 — Hoàn thiện & Tập duyệt** | TV4 hoàn tất Báo cáo (Chương 5, 6) + PowerPoint 14 slide; cả 4 người tổng duyệt chạy demo & chia phần thuyết trình | TV4 (chủ trì), cả nhóm rà soát | File Word/PDF + PowerPoint + Kịch bản Demo hoàn chỉnh |

---

## 4. Gợi ý phân chia phần thuyết trình (10–12 phút)

- **TV4 (2 phút):** Giới thiệu đề tài, bài toán, kiến trúc tổng thể 3 Projects & kết luận cuối bài.
- **TV3 (2.5 phút):** Dữ liệu, EDA, tiền xử lý 3 nhánh, Mô hình 1 (XGBoost) & trình bày nhanh Frontend UI.
- **TV2 (2.5 phút):** Mô hình 2 (YOLO11n-cls) & trình bày Project 1 (Backend FastAPI REST API + Swagger JSON).
- **TV1 (3 phút):** Mô hình 3 (DDAMFN), phân tích bảng so sánh công bằng 3 mô hình & điều khiển màn **Live Demo**.
