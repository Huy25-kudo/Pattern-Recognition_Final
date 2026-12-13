# Project 3 — Jupyter Notebooks (Hỗ trợ & Biểu diễn Trực quan)

Các thuật toán **tiền xử lý** (`src/preprocessing/`) và **huấn luyện** (`src/training/`) cho 3 mô hình đã được tách hoàn toàn sang module Python độc lập. Các Notebook trong `notebooks/` chỉ làm nhiệm vụ **hỗ trợ chạy nhanh, minh họa trực quan ảnh trước/sau xử lý, minh họa cách dữ liệu được nạp vào huấn luyện và báo cáo kết quả**:

| Notebook | Mục đích biểu diễn | Module Python tách riêng được gọi |
| :--- | :--- | :--- |
| `00_eda_data_exploration.ipynb` | Khám phá dữ liệu (EDA): phân bố lớp, KDE `EAR/MAR/Pitch`, tương quan. | `src/config.py`, `src/utils.py` |
| `01_prepare_data.ipynb` | Chạy chuẩn bị dữ liệu & **đối chiếu 4 cột** từ 1 ảnh gốc → 3 đầu vào sau tiền xử lý. | `src/training/prepare_dataset.py`, `src/preprocessing/*` |
| `02_train_member1_xgb.ipynb` | Minh họa **Ảnh gốc → Đo landmark EAR/MAR/PnP → Vector chuẩn hóa StandardScaler** → Biểu đồ kết quả XGBoost. | `src/preprocessing/tabular_preprocessor.py`, `src/training/train_xgb.py` |
| `03_train_member2_yolo.ipynb` | Minh họa **Ảnh gốc → Khung crop vuông → Ảnh RGB 224x224 → Ảnh Augmentation huấn luyện YOLO** → Kết quả & dự đoán mẫu. | `src/preprocessing/yolo_preprocessor.py`, `src/training/train_yolo.py` |
| `04_train_member3_ddamfn.ipynb` | Minh họa **Ảnh gốc → 5 điểm mốc ArcFace → Ảnh warpAffine 112x112 → Tensor (3,112,112) huấn luyện DDAMFN** → Kết quả & dự đoán mẫu. | `src/preprocessing/ddamfn_preprocessor.py`, `src/training/train_ddamfn.py` |
| `05_compare_results.ipynb` | Đọc `reports/*.json` và vẽ biểu đồ đối chiếu 3 mô hình. | `src/utils.py` |
| `06_test_rest_api.ipynb` | Kiểm thử End-to-End gọi trực tiếp **Project 1 REST API** từ Notebook. | `backend/main.py` |

> Bạn cũng có thể chạy trực tiếp từng mô hình từ terminal mà không cần mở Jupyter:
> - `python -m src.training.prepare_dataset`
> - `python -m src.training.train_xgb`
> - `python -m src.training.train_yolo`
> - `python -m src.training.train_ddamfn`
