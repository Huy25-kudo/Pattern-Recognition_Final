"""
================================================================================
[HƯỚNG DẪN THÀNH VIÊN PHỤ TRÁCH MODEL 2 — YOLO11n-cls (TRUNG BÌNH — NÊN DÙNG GPU)]
================================================================================
1. Điều kiện trước khi chạy:
   - Đã có thư mục `data/images_rgb/{train,val,test}/{0_alert,1_drowsy}/`
     (từ Bước 0: `01_prepare_data.ipynb`).
2. Những chỗ thành viên ĐƯỢC PHÉP tùy chỉnh để cải thiện độ chính xác:
   - Siêu tham số khi gọi `train_yolo_model()`: `epochs` (15–30), `batch_size` (32–64),
     `learning_rate`, `patience`, hoặc thử `pretrained_weights="yolo11s-cls.pt"`.
   - Có thể thêm tham số augmentation của Ultralytics vào `yolo_model.train(...)`
     như `hsv_v`, `erasing`, `dropout`, `weight_decay`.
3. Những chỗ KHÔNG ĐƯỢC ĐỔI (để Backend & Frontend nạp nóng tự động):
   - Kích thước ảnh chuẩn `YOLO_IMG_SIZE = 224` (nếu đổi phải đồng bộ ở `src/config.py`).
   - Đường dẫn file xuất ra:
       + Trọng số: `saved_models/member2_yolo.pt`
       + Báo cáo : `reports/member2_yolo11n_report.json`
4. Cách chạy:
   - Cách A (khuyên dùng — có ảnh minh họa & biểu đồ): mở `notebooks/03_train_member2_yolo.ipynb` và Run All.
   - Cách B (chạy nhanh qua terminal từ thư mục gốc):
       python -m src.training.train_yolo --epochs 15 --batch 32 --lr 0.001
5. Sản phẩm cần nộp lại cho nhóm trưởng:
   - `saved_models/member2_yolo.pt` và `reports/member2_yolo11n_report.json`.
================================================================================
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
import torch
from tqdm.auto import tqdm

from src.config import (
    CLASS_DISPLAY_NAMES,
    IMAGES_RGB_DIR,
    MEMBER2_MODEL_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
    YOLO_IMG_SIZE,
)
from src.data_loader import get_image_paths
from src.utils import save_report, set_seed


def _resolve_drowsy_idx(names: Any) -> int:
    if isinstance(names, dict):
        for idx, name in names.items():
            low = str(name).lower()
            if "1_drowsy" in low or low == "drowsy" or low == "1":
                return int(idx)
    return 1


def train_yolo_model(
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    pretrained_weights: str = "yolo11n-cls.pt",
    patience: int = 7,
    img_size: int = YOLO_IMG_SIZE,
    data_dir: Path = IMAGES_RGB_DIR,
    output_path: Path = MEMBER2_MODEL_PATH,
    device: Optional[Any] = None,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Huấn luyện YOLO11n-cls trên tập ảnh RGB 224x224, đánh giá trên tập Test đồng bộ,
    sao chép trọng số tốt nhất sang `saved_models/member2_yolo.pt` và xuất báo cáo JSON.
    """
    from ultralytics import YOLO

    set_seed(seed)
    target_device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    yolo_model = YOLO(pretrained_weights)
    train_results = yolo_model.train(
        data=str(data_dir),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        lr0=learning_rate,
        patience=patience,
        device=target_device,
        seed=seed,
        project=str(PROJECT_ROOT / "runs_yolo"),
        name="member2_yolo11n_cls",
        exist_ok=True,
    )

    run_dir = Path(train_results.save_dir)
    best_pt_path = run_dir / "weights" / "best.pt"

    # Đọc lịch sử huấn luyện để Notebook vẽ Learning Curve
    history: Dict[str, List[float]] = {}
    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        res_df = pd.read_csv(results_csv)
        res_df.columns = [c.strip() for c in res_df.columns]
        history = {
            "train_loss": res_df["train/loss"].tolist() if "train/loss" in res_df else [],
            "val_loss": res_df["val/loss"].tolist() if "val/loss" in res_df else [],
            "train_acc": res_df["metrics/accuracy_top1"].tolist() if "metrics/accuracy_top1" in res_df else [],
            "val_acc": res_df["metrics/accuracy_top1"].tolist() if "metrics/accuracy_top1" in res_df else [],
        }

    # Đánh giá trên tập Test đồng bộ
    best_model = YOLO(str(best_pt_path))
    drowsy_idx = _resolve_drowsy_idx(best_model.names)
    test_samples = get_image_paths(data_dir, split="test")

    y_true: List[int] = []
    y_prob: List[float] = []
    y_pred: List[int] = []
    latencies_ms: List[float] = []

    for img_path, label in tqdm(test_samples, desc="Đánh giá YOLO11n-cls (Test)"):
        img_bgr = cv2.imread(str(img_path))
        t0 = time.perf_counter()
        preds = best_model.predict(source=img_bgr, imgsz=img_size, verbose=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        prob_drowsy = float(preds[0].probs.data[drowsy_idx].item())
        y_true.append(label)
        y_prob.append(prob_drowsy)
        y_pred.append(int(prob_drowsy >= 0.5))
        latencies_ms.append(dt_ms)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt_path, output_path)

    avg_latency_ms = float(np.mean(latencies_ms[5:] if len(latencies_ms) > 10 else latencies_ms))
    model_size_mb = output_path.stat().st_size / (1024 * 1024)

    cls_report_text = classification_report(
        y_true,
        y_pred,
        target_names=[CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[1]],
        digits=4,
    )
    report = save_report(
        model_name="Member2_YOLO11n",
        y_true=y_true,
        y_pred=y_pred,
        latency_ms=avg_latency_ms,
        y_prob=y_prob,
        extra_metrics={"model_size_mb": round(model_size_mb, 3), "device": str(target_device)},
    )

    return {
        "run_dir": run_dir,
        "model_path": output_path,
        "history": history,
        "test_samples": test_samples,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "classification_report": cls_report_text,
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Model 2 — YOLO11n-cls (RGB Face 224x224)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weights", type=str, default="yolo11n-cls.pt")
    args = parser.parse_args()

    res = train_yolo_model(
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        pretrained_weights=args.weights,
    )
    print(res["classification_report"])


if __name__ == "__main__":
    main()
