# HƯỚNG DẪN LÀM VIỆC & CHẠY TỪNG BƯỚC CHO NHÓM

> 📋 **Xem bảng phân công chi tiết cho nhóm 4 thành viên (TV1–TV3 kỹ thuật + TV4 Báo cáo & PowerPoint) tại:** [`PHAN_CONG_4_THANH_VIEN.md`](PHAN_CONG_4_THANH_VIEN.md).

Tài liệu này hướng dẫn chi tiết cách cài môi trường và chạy từng bước mã nguồn cho các thành viên kỹ thuật. Chỉ cần đọc **Phần chung (Bước 1)** và đúng **Nhánh của mình** rồi làm theo từng bước bên dưới.

---

## 0. Quy tắc phối hợp để không bị xung đột code

- **Mỗi người chỉ chỉnh sửa các file thuộc phần của mình** (có ghi rõ trong bảng bên dưới).
- **KHÔNG tự ý đổi tên file trọng số, tên cột đặc trưng hoặc định dạng báo cáo JSON** trong `src/config.py`, vì Backend (Project 1) và Frontend (Project 2) tự động nhận diện theo đúng tên chuẩn:
  - XGBoost → `saved_models/member1_xgb.joblib` + `reports/member1_xgboost_report.json`
  - YOLO11n-cls → `saved_models/member2_yolo.pt` + `reports/member2_yolo11n_report.json`
  - DDAMFN → `saved_models/member3_ddamfn.pt` + `reports/member3_ddamfn_report.json`
- **Thứ tự bắt buộc:** Chỉ **1 người chạy Bước 2 (chuẩn bị dữ liệu)** rồi nén thư mục `data/` gửi cho 2 người còn lại. Không tự chia lại `splits.csv` để đảm bảo 3 mô hình được đánh giá công bằng trên cùng 1 tập Test.

---

## 1. Cài đặt môi trường (Tất cả 3 thành viên đều chạy)

Mở terminal (Windows PowerShell) tại thư mục gốc `drowsiness_project/`:

```powershell
# Bước 1.1: Tạo và kích hoạt môi trường ảo Python (khuyến nghị Python 3.10 - 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Bước 1.2: Nâng cấp pip và cài toàn bộ thư viện cần thiết
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý cho thành viên huấn luyện YOLO11n-cls hoặc DDAMFN có GPU NVIDIA:**
> Cài bản PyTorch có CUDA trước tại https://pytorch.org/get-started/locally/, sau đó mới chạy `pip install -r requirements.txt`.
> Nếu máy không có GPU, có thể tải thư mục dự án + thư mục `data/` lên **Google Colab** (chọn Runtime → T4 GPU) để train rồi tải 2 file kết quả về.

---

## 2. Bước chuẩn bị dữ liệu đồng bộ (Chỉ 1 người chạy, sau đó chia sẻ `data/`)

1. Mở Jupyter Lab:
   ```powershell
   jupyter lab
   ```
2. Mở file `notebooks/01_prepare_data.ipynb`.
3. **Chạy thử nhanh lần đầu (khuyên dùng):** đặt `MAX_SAMPLES_PER_CLASS = 1500` để kiểm tra toàn bộ pipeline chạy trơn tru trong vài phút.
4. **Chạy chính thức:** đặt `MAX_SAMPLES_PER_CLASS = None` và chạy hết notebook (hoặc chạy trực tiếp bằng lệnh terminal):
   ```powershell
   python -m src.training.prepare_dataset
   ```
5. Kiểm tra đã sinh đủ các thư mục trong `data/`:
   - `data/splits.csv` (bảng chia tập cố định 70% train / 15% val / 15% test)
   - `data/samples_raw/` (ảnh gốc mẫu dùng minh họa trên mọi máy)
   - `data/tabular/features.csv` (dữ liệu cho XGBoost)
   - `data/images_rgb/` (ảnh 224×224 cho YOLO11n-cls)
   - `data/images_aligned/` (ảnh căn chỉnh 112×112 cho DDAMFN)
6. **Nén toàn bộ thư mục `data/`** (`.zip`) gửi lên Google Drive / nhóm chat để 2 thành viên còn lại giải nén đè vào `drowsiness_project/data/`.

---

## 3. Nhiệm vụ & Cách chạy chi tiết từng thành viên

### 🔹 NHÁNH 1 — XGBoost (Nhẹ nhất — Chạy mượt trên CPU) + EDA & Frontend UI
- **Mức độ:** Nhẹ về phần cứng (train chỉ vài giây trên CPU).
- **Các file phụ trách:**
  - Tiền xử lý: `src/preprocessing/tabular_preprocessor.py`
  - Thuật toán huấn luyện: `src/training/train_xgb.py`
  - Notebook: `notebooks/00_eda_data_exploration.ipynb`, `notebooks/01_prepare_data.ipynb`, `notebooks/02_train_member1_xgb.ipynb`
  - Giao diện demo (Project 2): `frontend/`
- **Các bước thực hiện:**
  1. Giải nén thư mục `data/` (hoặc chạy Bước 2 ở trên).
  2. Chạy `notebooks/00_eda_data_exploration.ipynb` để lấy biểu đồ phân bố lớp, KDE `EAR/MAR/Pitch` và ma trận tương quan cho báo cáo.
  3. Mở `notebooks/02_train_member1_xgb.ipynb` → chạy tuần tự từ trên xuống dưới:
     - **Phần 1:** Xem hình minh họa ảnh gốc → vẽ landmark mắt/miệng → vector 7 đặc trưng.
     - **Phần 2:** Thử tinh chỉnh siêu tham số trong `XGB_CONFIG` (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`) để tối ưu `F1-Score` và `Recall` (khả năng bắt đúng lúc buồn ngủ).
     - **Phần 3:** Xem bảng dữ liệu sau `StandardScaler`, biểu đồ Feature Importance & Confusion Matrix.
     - *(Hoặc chạy nhanh từ terminal: `python -m src.training.train_xgb --n-estimators 300 --max-depth 6 --lr 0.05`)*
  4. **Kiểm tra & Nộp cho nhóm trưởng:**
     - [ ] `saved_models/member1_xgb.joblib`
     - [ ] `reports/member1_xgboost_report.json`
     - [ ] Ảnh chụp biểu đồ EDA, Feature Importance & Confusion Matrix (lưu sẵn output trong notebook).

---

### 🔸 NHÁNH 2 — YOLO11n-cls (Trung bình – Nặng về ảnh 224×224) + Backend REST API
- **Mức độ:** Nên chạy trên GPU hoặc Google Colab (ảnh 224×224); code dễ tinh chỉnh.
- **Các file phụ trách:**
  - Tiền xử lý: `src/preprocessing/yolo_preprocessor.py`
  - Thuật toán huấn luyện: `src/training/train_yolo.py`
  - Notebook: `notebooks/03_train_member2_yolo.ipynb`, `notebooks/06_test_rest_api.ipynb`
  - Backend REST API (Project 1): `backend/`, `tests/test_backend_api.py`
- **Các bước thực hiện:**
  1. Giải nén thư mục `data/` vào `drowsiness_project/data/` (cần `data/images_rgb/` và `data/samples_raw/`).
  2. Mở `notebooks/03_train_member2_yolo.ipynb` → chạy tuần tự:
     - **Phần 1:** Xem ví dụ trực quan **Ảnh gốc → Khung crop (+20% margin) → Ảnh 224×224 → 4 ảnh Augmentation khi train**.
     - **Phần 2:** Điều chỉnh siêu tham số trong `YOLO_CONFIG` (`epochs` 15–30, `batch_size` 32–64, `learning_rate`, hoặc thử so sánh `yolo11n-cls.pt` vs `yolo11s-cls.pt`).
     - **Phần 3:** Xem Learning Curve, Confusion Matrix và 4 ảnh dự đoán mẫu trên tập Test.
     - *(Hoặc chạy nhanh từ terminal: `python -m src.training.train_yolo --epochs 20 --batch 32 --lr 0.001`)*
  3. Kiểm thử Backend REST API (Project 1):
     ```powershell
     # Chạy unit test kiểm tra toàn bộ API
     python -m unittest discover -s tests -v
     ```
     Chạy `notebooks/06_test_rest_api.ipynb` để chứng minh API nhận sample và trả JSON chính xác.
  4. **Kiểm tra & Nộp cho nhóm trưởng:**
     - [ ] `saved_models/member2_yolo.pt`
     - [ ] `reports/member2_yolo11n_report.json`
     - [ ] Ảnh chụp Learning Curve, Confusion Matrix và Swagger UI (`/docs`).

---

### 🔴 NHÁNH 3 — DDAMFN (Khó & Nặng kỹ thuật nhất — PyTorch Deep Learning) + So sánh tổng hợp
- **Mức độ:** Cao nhất về kỹ thuật (PyTorch custom loop + Multi-Head Attention + `AttentionLoss`), rất nên dùng GPU / Colab.
- **Các file phụ trách:**
  - Tiền xử lý: `src/preprocessing/ddamfn_preprocessor.py`
  - Kiến trúc mạng: `src/models/ddamfn_arch.py`
  - Thuật toán huấn luyện: `src/training/train_ddamfn.py`
  - Notebook: `notebooks/04_train_ddamfn.ipynb`, `notebooks/05_compare_results.ipynb`
- **Các bước thực hiện:**
  1. Giải nén thư mục `data/` vào `drowsiness_project/data/` (cần `data/images_aligned/` và `data/samples_raw/`).
  1b. Đặt trọng số khởi tạo `saved_models/pretrained/ddamfn_affectnet8.pth` (checkpoint DDAMFN++ chính thức huấn luyện biểu cảm trên AffectNet-8, trích từ https://github.com/SainingZhang/DDAMFN — `DDAMFN++/checkpoints_ver2.0/affecnet8_epoch25_acc0.6469.pth`). Thiếu file này mô hình sẽ học từ đầu và gần như đoán ngẫu nhiên trên tài xế mới (tập DDD chỉ có ~28 tài xế).
  2. Mở `notebooks/04_train_ddamfn.ipynb` → chạy tuần tự:
     - **Phần 1:** Xem ví dụ trực quan **Ảnh gốc → 5 điểm mốc ArcFace → Ảnh `warpAffine` 112×112 → 4 ảnh Augmentation & Tensor `(3, 112, 112)` chuẩn hóa ImageNet**.
     - **Phần 2:** Điều chỉnh siêu tham số trong `DDAMFN_CONFIG` (`epochs` 6–12, `batch_size` 64, `learning_rate` 5e-5–2e-4, `num_head` 2 — khớp với trọng số pretrained, `dropout`, `att_loss_weight` 0.1, `samples_per_epoch`, `backbone_lr_mult` — mặc định 0 = đóng băng backbone). Checkpoint được chọn theo **Val ROC-AUC** trên tập chia theo tài xế.
     - **Phần 3:** Xem Learning Curve, Confusion Matrix và 4 ảnh dự đoán mẫu trên tập Test.
     - *(Hoặc chạy nhanh từ terminal: `python -m src.training.train_ddamfn --epochs 8 --batch 64 --lr 1e-4 --workers 2`)*
  3. Sau khi gom đủ 3 file JSON trong `reports/` từ cả nhóm, chạy `notebooks/05_compare_results.ipynb` để xuất bảng & biểu đồ so sánh công bằng `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Latency (ms)`, `FPS`.
  4. **Kiểm tra & Nộp cho nhóm trưởng:**
     - [ ] `saved_models/member3_ddamfn.pt`
     - [ ] `reports/member3_ddamfn_report.json`
     - [ ] Kết quả tổng hợp từ `05_compare_results.ipynb`.

---

## 4. Bước ghép bài & Chạy Demo hoàn chỉnh (Cả 3 Projects)

Sau khi gom đủ 3 file trọng số vào `saved_models/` và 3 file báo cáo vào `reports/`:

1. **Terminal 1 — Chạy Project 1 (Backend REST API — No UI, cổng 8000):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
   ```
   - Kiểm tra Swagger UI: `http://127.0.0.1:8000/docs`
   - Kiểm tra trạng thái nạp đủ 3/3 model: `http://127.0.0.1:8000/health`

2. **Terminal 2 — Chạy Project 2 (Frontend Demo UI, cổng 3000):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python frontend/serve.py --port 3000
   ```
   - Mở trình duyệt: `http://127.0.0.1:3000`
   - Kiểm tra góc trên bên phải hiện **`API Online (3/3)`**.
   - Demo lần lượt 3 tab: **Phân tích ảnh** (chọn chế độ *So sánh cả 3 mô hình*) → **Webcam trực tiếp** → **Mô phỏng chỉ số**.

---

## 5. Xử lý nhanh các lỗi thường gặp

| Lỗi gặp phải | Nguyên nhân & Cách khắc phục |
| :--- | :--- |
| `FileNotFoundError: data/tabular/features.csv` hoặc `data/images_rgb/train` | Chưa chạy Bước 2 (`01_prepare_data.ipynb`) hoặc chưa giải nén đúng thư mục `data/` vào gốc dự án. |
| `ModuleNotFoundError: No module named 'src'` | Đang đứng sai thư mục khi chạy terminal. Phải `cd drowsiness_project` trước khi chạy `python -m ...` hoặc `uvicorn ...`. |
| `mediapipe ... không hỗ trợ mp.solutions.face_mesh` | Cài nhầm bản mediapipe mới hơn. Chạy: `pip install "mediapipe>=0.10.9,<0.10.21"`. |
| `DataLoader worker exited unexpectedly` trên Windows (DDAMFN) | Giữ `num_workers=0` (mặc định đã đặt sẵn `0` cho Windows). |
| Giao diện hiện `API Online (0/3)` dù đã copy file model | Kiểm tra đúng tên file trong `saved_models/` rồi bấm nút **🔄** ở góc phải Header để nạp nóng. |
