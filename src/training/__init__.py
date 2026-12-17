"""
Package huấn luyện đã tách riêng biệt cho từng mô hình:

- `prepare_dataset.py` : Tải dataset, chia splits.csv cố định và gọi 3 preprocessor riêng biệt
- `train_xgb.py`       : [Model 1 — XGBoost] Huấn luyện & đánh giá Pipeline StandardScaler + XGBClassifier
- `train_yolo.py`      : [Model 2 — YOLO11n-cls] Huấn luyện & đánh giá Ultralytics YOLO11n-cls
- `train_ddamfn.py`    : [Model 3 — DDAMFN] Huấn luyện & đánh giá PyTorch DDAMFN + AttentionLoss
"""

from src.training.prepare_dataset import (
    build_synced_datasets,
    create_splits,
    discover_dataset_images,
    extract_subject_id,
    rebuild_tabular_features,
    rebuild_yolo_dataset,
    resplit_existing_datasets,
)
from src.training.benchmark_e2e import run_e2e_benchmark
from src.training.train_ddamfn import train_ddamfn_model
from src.training.train_xgb import train_xgboost_model
from src.training.train_yolo import train_yolo_model

__all__ = [
    "extract_subject_id",
    "discover_dataset_images",
    "create_splits",
    "build_synced_datasets",
    "resplit_existing_datasets",
    "rebuild_tabular_features",
    "rebuild_yolo_dataset",
    "train_xgboost_model",
    "train_yolo_model",
    "train_ddamfn_model",
    "run_e2e_benchmark",
]
