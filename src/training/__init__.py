"""
Package huấn luyện đã tách riêng biệt cho từng mô hình:

- `prepare_dataset.py` : Tải dataset, chia splits.csv cố định và gọi 3 preprocessor riêng biệt
- `train_xgb.py`       : [Model 1 — XGBoost] Huấn luyện & đánh giá Pipeline StandardScaler + XGBClassifier
- `train_yolo.py`      : [Model 2 — YOLO11n-cls] Huấn luyện & đánh giá Ultralytics YOLO11n-cls
- `train_ddamfn.py`    : [Model 3 — DDAMFN] Huấn luyện & đánh giá PyTorch DDAMFN + AttentionLoss
"""

from src.training.prepare_dataset import build_synced_datasets, create_splits, discover_dataset_images
from src.training.train_ddamfn import train_ddamfn_model
from src.training.train_xgb import train_xgboost_model
from src.training.train_yolo import train_yolo_model

__all__ = [
    "discover_dataset_images",
    "create_splits",
    "build_synced_datasets",
    "train_xgboost_model",
    "train_yolo_model",
    "train_ddamfn_model",
]
