# Project 3 — Jupyter Notebooks

Logic tiền xử lý (`src/preprocessing/`) và huấn luyện (`src/training/`) được tách thành module Python độc lập. Các notebook dưới đây dùng để chạy quy trình, trực quan hóa dữ liệu trước/sau xử lý và tổng hợp báo cáo:

| Notebook | Mục đích | Module chính |
| :--- | :--- | :--- |
| `00_eda_data_exploration.ipynb` | Khám phá dữ liệu (EDA): phân phối lớp, KDE `EAR/MAR/Pitch`, tương quan | `src/config.py`, `src/utils.py` |
| `01_prepare_data.ipynb` | Tải DDD, chia Subject-Disjoint (`70/15/15`) & xuất đồng bộ 3 nhánh dữ liệu | `src/training/prepare_dataset.py` |
| `02_train_xgb.ipynb` | Tiền xử lý 7 đặc trưng hình học, huấn luyện & đánh giá **XGBoost** | `src/training/train_xgb.py` |
| `03_train_yolo.ipynb` | Tiền xử lý 4-Grid 224×224, huấn luyện & đánh giá **YOLO11n-cls** | `src/training/train_yolo.py` |
| `04_train_ddamfn.ipynb` | Căn chỉnh khuôn mặt 112×112, huấn luyện & đánh giá **DDAMFN** | `src/training/train_ddamfn.py` |
| `05_compare_results.ipynb` | Đọc `reports/*.json` và vẽ biểu đồ đối chiếu 3 mô hình | `src/utils.py` |
| `06_test_rest_api.ipynb` | Kiểm thử End-to-End gọi trực tiếp REST API Project 1 | `backend/main.py` |

## Chạy nhanh qua Terminal (tùy chọn)

```bash
python -m src.training.prepare_dataset
python -m src.training.train_xgb
python -m src.training.train_yolo
python -m src.training.train_ddamfn
```
