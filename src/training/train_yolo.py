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
   - Cách A (khuyên dùng — có ảnh minh họa, log train, bảng thước đo & biểu đồ):
       mở `notebooks/03_train_yolo.ipynb` và Run All.
   - Cách B (chạy nhanh qua terminal từ thư mục gốc):
       python -m src.training.train_yolo --epochs 15 --batch 32 --lr 0.001
5. Sản phẩm cần nộp lại cho nhóm trưởng:
   - `saved_models/member2_yolo.pt` và `reports/member2_yolo11n_report.json`.
================================================================================
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import platform
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
from tqdm.auto import tqdm

from src.config import (
    CLASS_DISPLAY_NAMES,
    IMAGES_RGB_DIR,
    MEMBER2_MODEL_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORT_DIR,
    YOLO_IMG_SIZE,
)
from src.data_loader import get_image_paths
from src.utils import save_report, set_seed


def format_duration(seconds: float) -> str:
    """Định dạng thời gian (giây) thành chuỗi HH:MM:SS dễ đọc."""
    total_sec = max(0.0, float(seconds))
    hours = int(total_sec // 3600)
    minutes = int((total_sec % 3600) // 60)
    secs = total_sec % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    return f"{minutes:02d}:{secs:05.2f}"


def _resolve_drowsy_idx(names: Any) -> int:
    if isinstance(names, dict):
        for idx, name in names.items():
            low = str(name).lower()
            if "1_drowsy" in low or low == "drowsy" or low == "1":
                return int(idx)
    return 1


def _get_device_display_name(target_device: Any) -> str:
    if str(target_device).lower() != "cpu" and torch.cuda.is_available():
        try:
            idx = int(target_device) if str(target_device).isdigit() else 0
            return f"CUDA:{idx} ({torch.cuda.get_device_name(idx)})"
        except Exception:
            return f"CUDA ({target_device})"
    cpu_name = platform.processor() or platform.machine() or "CPU"
    return f"CPU ({cpu_name})"


def parse_yolo_results_csv(
    results_csv: Path,
) -> Tuple[pd.DataFrame, Dict[str, List[float]], Dict[str, Any]]:
    """
    Đọc file `results.csv` của Ultralytics YOLO classification thành:
    - `train_log_df`: Bảng log chi tiết từng epoch (loss, acc, lr, thời gian/epoch, best epoch).
    - `history`: Dict các chuỗi số phục vụ vẽ biểu đồ.
    - `meta`: Thống kê best_epoch, best_val_acc, best_val_loss, epochs_completed, csv_total_time_sec.
    """
    empty_df = pd.DataFrame(
        columns=[
            "epoch",
            "train_loss",
            "val_loss",
            "val_acc_top1",
            "val_acc_top5",
            "lr",
            "epoch_time_sec",
            "cumulative_time_sec",
            "is_best",
        ]
    )
    empty_history: Dict[str, List[float]] = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_acc_top5": [],
        "train_acc": [],
        "lr": [],
        "epoch_time_sec": [],
        "cumulative_time_sec": [],
    }
    empty_meta: Dict[str, Any] = {
        "epochs_completed": 0,
        "best_epoch": None,
        "best_val_acc": None,
        "best_val_loss": None,
        "csv_total_time_sec": 0.0,
        "avg_epoch_time_sec": 0.0,
    }

    if not results_csv.exists():
        return empty_df, empty_history, empty_meta

    res_df = pd.read_csv(results_csv)
    if res_df.empty:
        return empty_df, empty_history, empty_meta

    res_df.columns = [c.strip() for c in res_df.columns]

    epochs_col = (
        res_df["epoch"].astype(int)
        if "epoch" in res_df.columns
        else pd.Series(range(1, len(res_df) + 1), dtype=int)
    )
    train_loss = res_df["train/loss"].astype(float) if "train/loss" in res_df.columns else pd.Series([np.nan] * len(res_df))
    val_loss = res_df["val/loss"].astype(float) if "val/loss" in res_df.columns else pd.Series([np.nan] * len(res_df))
    val_acc1 = (
        res_df["metrics/accuracy_top1"].astype(float)
        if "metrics/accuracy_top1" in res_df.columns
        else pd.Series([np.nan] * len(res_df))
    )
    val_acc5 = (
        res_df["metrics/accuracy_top5"].astype(float)
        if "metrics/accuracy_top5" in res_df.columns
        else pd.Series([np.nan] * len(res_df))
    )
    lr_col = res_df["lr/pg0"].astype(float) if "lr/pg0" in res_df.columns else pd.Series([np.nan] * len(res_df))

    if "time" in res_df.columns:
        cum_time = res_df["time"].astype(float)
        epoch_time = cum_time.diff().fillna(cum_time).clip(lower=0.0)
    else:
        cum_time = pd.Series([0.0] * len(res_df), dtype=float)
        epoch_time = pd.Series([0.0] * len(res_df), dtype=float)

    train_log_df = pd.DataFrame(
        {
            "epoch": epochs_col,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc_top1": val_acc1,
            "val_acc_top5": val_acc5,
            "lr": lr_col,
            "epoch_time_sec": epoch_time,
            "cumulative_time_sec": cum_time,
        }
    )

    # Xác định best epoch: ưu tiên val_acc_top1 cao nhất, nếu bằng nhau chọn val_loss nhỏ nhất
    best_idx = 0
    if not train_log_df["val_acc_top1"].isna().all():
        ranked = train_log_df.sort_values(
            by=["val_acc_top1", "val_loss"],
            ascending=[False, True],
        )
        best_idx = int(ranked.index[0])

    train_log_df["is_best"] = False
    train_log_df.loc[best_idx, "is_best"] = True

    history = {
        "epochs": train_log_df["epoch"].tolist(),
        "train_loss": train_log_df["train_loss"].tolist(),
        "val_loss": train_log_df["val_loss"].tolist(),
        "val_acc": train_log_df["val_acc_top1"].tolist(),
        "val_acc_top5": train_log_df["val_acc_top5"].tolist(),
        # Giữ key train_acc để tương thích ngược với hàm plot_learning_curves cũ
        "train_acc": train_log_df["val_acc_top1"].tolist(),
        "lr": train_log_df["lr"].tolist(),
        "epoch_time_sec": train_log_df["epoch_time_sec"].tolist(),
        "cumulative_time_sec": train_log_df["cumulative_time_sec"].tolist(),
    }

    csv_total_time = float(cum_time.iloc[-1]) if len(cum_time) > 0 else 0.0
    avg_ep_time = float(epoch_time.mean()) if len(epoch_time) > 0 else 0.0

    meta = {
        "epochs_completed": int(len(train_log_df)),
        "best_epoch": int(train_log_df.loc[best_idx, "epoch"]),
        "best_val_acc": round(float(train_log_df.loc[best_idx, "val_acc_top1"]), 5),
        "best_val_loss": round(float(train_log_df.loc[best_idx, "val_loss"]), 5),
        "csv_total_time_sec": round(csv_total_time, 2),
        "avg_epoch_time_sec": round(avg_ep_time, 2),
    }

    return train_log_df, history, meta


def compute_detailed_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float],
    latencies_ms: Sequence[float],
    model_size_mb: Optional[float] = None,
    total_params: Optional[int] = None,
    train_time_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tính toán toàn diện các thước đo đánh giá phân loại nhị phân (Tỉnh táo vs Buồn ngủ)
    cùng thống kê tốc độ suy luận và tạo các bảng DataFrame sẵn sàng hiển thị trong Notebook.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    lat_arr = np.asarray(latencies_ms, dtype=float)
    lat_warm = lat_arr[5:] if len(lat_arr) > 10 else lat_arr

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1_bin = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true_arr, y_pred_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if len(np.unique(y_true_arr)) > 1:
        try:
            roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
            pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
        except ValueError:
            pass

    lat_mean = float(np.mean(lat_warm)) if len(lat_warm) > 0 else 0.0
    lat_median = float(np.median(lat_warm)) if len(lat_warm) > 0 else 0.0
    lat_p95 = float(np.percentile(lat_warm, 95)) if len(lat_warm) > 0 else 0.0
    lat_min = float(np.min(lat_warm)) if len(lat_warm) > 0 else 0.0
    lat_max = float(np.max(lat_warm)) if len(lat_warm) > 0 else 0.0
    fps = float(1000.0 / max(lat_mean, 1e-6))

    # Bảng theo từng lớp từ classification_report(output_dict=True)
    cls_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=[CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[1]],
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for key, display_lbl in [
        (CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[0]),
        (CLASS_DISPLAY_NAMES[1], CLASS_DISPLAY_NAMES[1]),
        ("macro avg", "Macro Avg"),
        ("weighted avg", "Weighted Avg"),
    ]:
        if key in cls_dict:
            row = cls_dict[key]
            per_class_rows.append(
                {
                    "Lớp / Nhóm": display_lbl,
                    "Precision": round(float(row["precision"]), 4),
                    "Recall": round(float(row["recall"]), 4),
                    "F1-Score": round(float(row["f1-score"]), 4),
                    "Support (Số mẫu)": int(row["support"]),
                }
            )
    per_class_df = pd.DataFrame(per_class_rows)

    summary_rows = [
        ("Accuracy", f"{acc:.4f} ({acc * 100:.2f}%)", "Tỷ lệ dự đoán đúng tổng thể trên tập Test"),
        ("Balanced Accuracy", f"{bal_acc:.4f} ({bal_acc * 100:.2f}%)", "Trung bình Recall 2 lớp (công bằng khi mất cân bằng)"),
        ("Precision (Buồn ngủ)", f"{prec:.4f} ({prec * 100:.2f}%)", "Độ chính xác khi cảnh báo buồn ngủ (ít báo động giả)"),
        ("Recall / Sensitivity (Buồn ngủ)", f"{rec:.4f} ({rec * 100:.2f}%)", "Khả năng phát hiện đúng ca buồn ngủ (QUAN TRỌNG NHẤT)"),
        ("Specificity (Tỉnh táo)", f"{specificity:.4f} ({specificity * 100:.2f}%)", "Khả năng nhận đúng trạng thái tỉnh táo"),
        ("F1-Score (Buồn ngủ)", f"{f1_bin:.4f}", "Trung bình điều hòa giữa Precision & Recall lớp Buồn ngủ"),
        ("Macro F1-Score", f"{macro_f1:.4f}", "Trung bình F1 đều giữa 2 lớp"),
        ("Weighted F1-Score", f"{weighted_f1:.4f}", "Trung bình F1 theo trọng số số mẫu từng lớp"),
        ("ROC-AUC", f"{roc_auc:.4f}" if roc_auc is not None else "N/A", "Diện tích dưới đường cong ROC (độ phân tách 2 lớp)"),
        ("PR-AUC (Average Precision)", f"{pr_auc:.4f}" if pr_auc is not None else "N/A", "Diện tích dưới đường cong Precision-Recall"),
        ("MCC (Matthews Corr. Coef.)", f"{mcc:.4f}", "Hệ số tương quan Matthews (-1 -> +1, chuẩn cho phân loại nhị phân)"),
        ("Confusion Matrix (TN / FP / FN / TP)", f"TN={tn} | FP={fp} | FN={fn} | TP={tp}", "Chi tiết dự đoán đúng/sai"),
        ("False Positive Rate (FPR)", f"{fpr:.4f} ({fpr * 100:.2f}%)", "Tỷ lệ báo động giả (Tỉnh táo bị đoán nhầm Buồn ngủ)"),
        ("False Negative Rate (FNR)", f"{fnr:.4f} ({fnr * 100:.2f}%)", "Tỷ lệ bỏ sót buồn ngủ (càng thấp càng an toàn)"),
        ("Inference Latency (Mean / Median / P95)", f"{lat_mean:.2f} / {lat_median:.2f} / {lat_p95:.2f} ms", "Thời gian suy luận trên 1 ảnh khuôn mặt"),
        ("Throughput (FPS)", f"{fps:.1f} FPS", "Số khung hình xử lý trung bình mỗi giây"),
    ]
    if train_time_sec is not None:
        summary_rows.append(
            ("Tổng thời gian huấn luyện", f"{format_duration(train_time_sec)} ({train_time_sec:.1f}s)", "Tổng thời gian train toàn bộ các epoch")
        )
    if total_params is not None:
        summary_rows.append(
            ("Tổng số tham số (Parameters)", f"{total_params:,} ({total_params / 1e6:.2f}M)", "Độ phức tạp kiến trúc mạng YOLO11-cls")
        )
    if model_size_mb is not None:
        summary_rows.append(
            ("Kích thước mô hình (best.pt)", f"{model_size_mb:.3f} MB", "Dung lượng file trọng số xuất ra")
        )

    metrics_summary_df = pd.DataFrame(summary_rows, columns=["Thước đo đánh giá", "Giá trị", "Ý nghĩa"])

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1_bin, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "mcc": round(mcc, 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "latency_mean_ms": round(lat_mean, 3),
        "latency_median_ms": round(lat_median, 3),
        "latency_p95_ms": round(lat_p95, 3),
        "latency_min_ms": round(lat_min, 3),
        "latency_max_ms": round(lat_max, 3),
        "fps": round(fps, 2),
        "per_class_df": per_class_df,
        "metrics_summary_df": metrics_summary_df,
    }


def _evaluate_yolo_on_test(
    best_pt_path: Path,
    data_dir: Path,
    img_size: int,
) -> Dict[str, Any]:
    """Chạy đánh giá trọng số `best_pt_path` trên toàn bộ tập Test đồng bộ."""
    from ultralytics import YOLO

    eval_t0 = time.perf_counter()
    best_model = YOLO(str(best_pt_path))
    total_params = sum(p.numel() for p in best_model.model.parameters())
    trainable_params = sum(p.numel() for p in best_model.model.parameters() if p.requires_grad)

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

    eval_time_sec = time.perf_counter() - eval_t0
    return {
        "test_samples": test_samples,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "latencies_ms": latencies_ms,
        "eval_time_sec": round(eval_time_sec, 2),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
    }


def _build_training_summary_df(training_timing: Dict[str, Any]) -> pd.DataFrame:
    rows = [
        ("Mô hình Pretrained", str(training_timing.get("pretrained_weights", "N/A"))),
        ("Thiết bị huấn luyện", str(training_timing.get("device_name", "N/A"))),
        ("Kích thước ảnh đầu vào", f"{training_timing.get('img_size', YOLO_IMG_SIZE)} x {training_timing.get('img_size', YOLO_IMG_SIZE)}"),
        ("Batch Size / Learning Rate", f"{training_timing.get('batch_size', 'N/A')} / {training_timing.get('learning_rate', 'N/A')}"),
        ("Số Epoch (Hoàn thành / Cấu hình)", f"{training_timing.get('epochs_completed', 0)} / {training_timing.get('epochs_configured', 'N/A')}"),
        ("Best Epoch", f"Epoch {training_timing.get('best_epoch', 'N/A')} (Val Acc = {training_timing.get('best_val_acc', 'N/A')}, Val Loss = {training_timing.get('best_val_loss', 'N/A')})"),
        ("Thời điểm bắt đầu train", str(training_timing.get("train_start_time", "N/A"))),
        ("Thời điểm kết thúc train", str(training_timing.get("train_end_time", "N/A"))),
        ("Tổng thời gian huấn luyện", f"{training_timing.get('train_time_formatted', 'N/A')} ({training_timing.get('train_time_sec', 0.0):.2f} giây)"),
        ("Thời gian trung bình / Epoch", f"{training_timing.get('avg_epoch_time_formatted', 'N/A')} ({training_timing.get('avg_epoch_time_sec', 0.0):.2f} giây)"),
        ("Thời gian đánh giá tập Test", f"{format_duration(training_timing.get('eval_time_sec', 0.0))} ({training_timing.get('eval_time_sec', 0.0):.2f} giây)"),
    ]
    return pd.DataFrame(rows, columns=["Thông số huấn luyện", "Giá trị"])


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
    log_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Huấn luyện YOLO11n-cls trên tập ảnh RGB 224x224, ghi log chi tiết từng epoch và
    thời gian huấn luyện, đánh giá toàn diện trên tập Test đồng bộ, sao chép trọng số
    tốt nhất sang `saved_models/member2_yolo.pt` và xuất báo cáo JSON + CSV log.
    """
    from ultralytics import YOLO

    set_seed(seed)
    target_device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    device_name = _get_device_display_name(target_device)

    out_log_dir = Path(log_dir) if log_dir is not None else REPORT_DIR
    out_log_dir.mkdir(parents=True, exist_ok=True)

    train_start_wall = datetime.now()
    train_t0 = time.perf_counter()
    epoch_t0 = [train_t0]
    live_logs: List[str] = []

    header_lines = [
        "=" * 88,
        f"[START] HUẤN LUYỆN MODEL 2 — YOLO11-CLS ({pretrained_weights})",
        f"  Thời gian bắt đầu : {train_start_wall.strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Thiết bị          : {device_name}",
        f"  Cấu hình          : epochs={epochs}, batch_size={batch_size}, lr0={learning_rate}, imgsz={img_size}, patience={patience}, seed={seed}",
        f"  Thư mục dữ liệu   : {data_dir}",
        "=" * 88,
    ]
    for line in header_lines:
        print(line)
        live_logs.append(line)

    yolo_model = YOLO(pretrained_weights)

    def _on_fit_epoch_end(trainer: Any) -> None:
        now_t = time.perf_counter()
        ep_dur = now_t - epoch_t0[0]
        elapsed = now_t - train_t0
        epoch_t0[0] = now_t

        ep_idx = int(getattr(trainer, "epoch", 0)) + 1
        total_ep = int(getattr(trainer, "epochs", epochs))

        metrics = getattr(trainer, "metrics", {}) or {}
        val_acc1 = metrics.get("metrics/accuracy_top1", float("nan"))
        val_loss = metrics.get("val/loss", float("nan"))

        tloss = getattr(trainer, "tloss", None)
        if tloss is not None:
            try:
                train_loss = float(tloss.item() if hasattr(tloss, "item") else np.mean(tloss))
            except Exception:
                train_loss = float("nan")
        else:
            train_loss = float("nan")

        lr_dict = getattr(trainer, "lr", {}) or {}
        cur_lr = float(lr_dict.get("lr/pg0", learning_rate)) if isinstance(lr_dict, dict) else float("nan")

        log_line = (
            f"[Epoch {ep_idx:02d}/{total_ep:02d}] "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_top1_acc={val_acc1:.4f} | lr={cur_lr:.6f} | "
            f"epoch_time={ep_dur:.1f}s | elapsed={format_duration(elapsed)}"
        )
        print(log_line)
        live_logs.append(log_line)

    yolo_model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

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

    train_end_wall = datetime.now()
    total_train_time_sec = time.perf_counter() - train_t0

    run_dir = Path(train_results.save_dir)
    best_pt_path = run_dir / "weights" / "best.pt"
    if not best_pt_path.exists():
        best_pt_path = run_dir / "weights" / "last.pt"

    # Đọc lịch sử huấn luyện chi tiết từ results.csv
    results_csv = run_dir / "results.csv"
    train_log_df, history, csv_meta = parse_yolo_results_csv(results_csv)

    epochs_completed = csv_meta["epochs_completed"] or epochs
    avg_epoch_time_sec = (
        csv_meta["avg_epoch_time_sec"]
        if csv_meta["avg_epoch_time_sec"] > 0
        else (total_train_time_sec / max(epochs_completed, 1))
    )

    footer_lines = [
        "-" * 88,
        f"[DONE] HOÀN TẤT HUẤN LUYỆN ({epochs_completed}/{epochs} epochs)",
        f"  Thời gian kết thúc    : {train_end_wall.strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Tổng thời gian train  : {format_duration(total_train_time_sec)} ({total_train_time_sec:.2f} giây)",
        f"  Trung bình / epoch    : {format_duration(avg_epoch_time_sec)} ({avg_epoch_time_sec:.2f} giây)",
        f"  Best Epoch            : {csv_meta['best_epoch']} (Val Top-1 Acc={csv_meta['best_val_acc']}, Val Loss={csv_meta['best_val_loss']})",
        "-" * 88,
    ]
    for line in footer_lines:
        print(line)
        live_logs.append(line)

    # Đánh giá trên tập Test đồng bộ
    eval_out = _evaluate_yolo_on_test(best_pt_path=best_pt_path, data_dir=Path(data_dir), img_size=img_size)
    test_samples = eval_out["test_samples"]
    y_true = eval_out["y_true"]
    y_pred = eval_out["y_pred"]
    y_prob = eval_out["y_prob"]
    latencies_ms = eval_out["latencies_ms"]
    eval_time_sec = eval_out["eval_time_sec"]
    total_params = eval_out["total_params"]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt_path, output_path)
    model_size_mb = output_path.stat().st_size / (1024 * 1024)

    detailed = compute_detailed_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        latencies_ms=latencies_ms,
        model_size_mb=model_size_mb,
        total_params=total_params,
        train_time_sec=total_train_time_sec,
    )

    cls_report_text = classification_report(
        y_true,
        y_pred,
        target_names=[CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[1]],
        digits=4,
        zero_division=0,
    )

    training_timing: Dict[str, Any] = {
        "pretrained_weights": pretrained_weights,
        "device": str(target_device),
        "device_name": device_name,
        "img_size": int(img_size),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "patience": int(patience),
        "seed": int(seed),
        "epochs_configured": int(epochs),
        "epochs_completed": int(epochs_completed),
        "best_epoch": csv_meta["best_epoch"],
        "best_val_acc": csv_meta["best_val_acc"],
        "best_val_loss": csv_meta["best_val_loss"],
        "train_start_time": train_start_wall.strftime("%Y-%m-%d %H:%M:%S"),
        "train_end_time": train_end_wall.strftime("%Y-%m-%d %H:%M:%S"),
        "train_time_sec": round(total_train_time_sec, 2),
        "train_time_formatted": format_duration(total_train_time_sec),
        "avg_epoch_time_sec": round(avg_epoch_time_sec, 2),
        "avg_epoch_time_formatted": format_duration(avg_epoch_time_sec),
        "eval_time_sec": eval_time_sec,
    }
    train_summary_df = _build_training_summary_df(training_timing)

    # Lưu log huấn luyện ra CSV & TXT
    train_log_csv_path = out_log_dir / "member2_yolo11n_train_log.csv"
    if not train_log_df.empty:
        train_log_df.to_csv(train_log_csv_path, index=False, encoding="utf-8-sig")

    train_log_txt_path = out_log_dir / "member2_yolo11n_train_log.txt"
    live_logs.append("\n=== CLASSIFICATION REPORT (TEST SET) ===")
    live_logs.append(cls_report_text)
    with open(train_log_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(live_logs) + "\n")

    extra_metrics = {
        "model_size_mb": round(model_size_mb, 3),
        "total_params": total_params,
        "device": str(target_device),
        "device_name": device_name,
        "pretrained_weights": pretrained_weights,
        "img_size": int(img_size),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "epochs_configured": int(epochs),
        "epochs_completed": int(epochs_completed),
        "best_epoch": csv_meta["best_epoch"],
        "best_val_acc": csv_meta["best_val_acc"],
        "best_val_loss": csv_meta["best_val_loss"],
        "train_start_time": training_timing["train_start_time"],
        "train_end_time": training_timing["train_end_time"],
        "train_time_sec": training_timing["train_time_sec"],
        "train_time_formatted": training_timing["train_time_formatted"],
        "avg_epoch_time_sec": training_timing["avg_epoch_time_sec"],
        "eval_time_sec": eval_time_sec,
        "balanced_accuracy": detailed["balanced_accuracy"],
        "specificity": detailed["specificity"],
        "macro_f1": detailed["macro_f1"],
        "weighted_f1": detailed["weighted_f1"],
        "pr_auc": detailed["pr_auc"],
        "mcc": detailed["mcc"],
        "fpr": detailed["fpr"],
        "fnr": detailed["fnr"],
        "latency_median_ms": detailed["latency_median_ms"],
        "latency_p95_ms": detailed["latency_p95_ms"],
        "train_log_csv": str(train_log_csv_path),
        "train_log_txt": str(train_log_txt_path),
    }

    report = save_report(
        model_name="Member2_YOLO11n",
        y_true=y_true,
        y_pred=y_pred,
        latency_ms=detailed["latency_mean_ms"],
        y_prob=y_prob,
        extra_metrics=extra_metrics,
        report_dir=out_log_dir,
    )

    return {
        "run_dir": run_dir,
        "model_path": output_path,
        "history": history,
        "train_log_df": train_log_df,
        "train_log_lines": live_logs,
        "train_log_csv_path": train_log_csv_path,
        "train_log_txt_path": train_log_txt_path,
        "training_timing": training_timing,
        "train_summary_df": train_summary_df,
        "detailed_metrics": detailed,
        "metrics_summary_df": detailed["metrics_summary_df"],
        "per_class_df": detailed["per_class_df"],
        "latencies_ms": latencies_ms,
        "test_samples": test_samples,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "classification_report": cls_report_text,
        "report": report,
    }


def evaluate_existing_yolo_run(
    run_dir: Path = PROJECT_ROOT / "runs_yolo" / "member2_yolo11n_cls",
    weights_path: Optional[Path] = None,
    data_dir: Path = IMAGES_RGB_DIR,
    output_path: Path = MEMBER2_MODEL_PATH,
    img_size: int = YOLO_IMG_SIZE,
    log_dir: Optional[Path] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Nạp lại một lần huấn luyện YOLO đã có sẵn (từ `runs_yolo/member2_yolo11n_cls`
    hoặc `saved_models/member2_yolo.pt`) để xuất đầy đủ log train, thời gian train,
    bảng thước đo đánh giá và dữ liệu vẽ biểu đồ mà không cần train lại từ đầu.
    """
    run_dir = Path(run_dir)
    out_log_dir = Path(log_dir) if log_dir is not None else REPORT_DIR
    out_log_dir.mkdir(parents=True, exist_ok=True)

    if weights_path is not None:
        best_pt_path = Path(weights_path)
    elif (run_dir / "weights" / "best.pt").exists():
        best_pt_path = run_dir / "weights" / "best.pt"
    elif Path(output_path).exists():
        best_pt_path = Path(output_path)
    else:
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số YOLO tại {run_dir / 'weights' / 'best.pt'} hoặc {output_path}"
        )

    results_csv = run_dir / "results.csv"
    train_log_df, history, csv_meta = parse_yolo_results_csv(results_csv)
    total_train_time_sec = csv_meta["csv_total_time_sec"]
    avg_epoch_time_sec = csv_meta["avg_epoch_time_sec"]

    eval_out = _evaluate_yolo_on_test(best_pt_path=best_pt_path, data_dir=Path(data_dir), img_size=img_size)
    y_true = eval_out["y_true"]
    y_pred = eval_out["y_pred"]
    y_prob = eval_out["y_prob"]
    latencies_ms = eval_out["latencies_ms"]
    model_size_mb = best_pt_path.stat().st_size / (1024 * 1024)

    detailed = compute_detailed_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        latencies_ms=latencies_ms,
        model_size_mb=model_size_mb,
        total_params=eval_out["total_params"],
        train_time_sec=total_train_time_sec if total_train_time_sec > 0 else None,
    )

    cls_report_text = classification_report(
        y_true,
        y_pred,
        target_names=[CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[1]],
        digits=4,
        zero_division=0,
    )

    training_timing: Dict[str, Any] = {
        "pretrained_weights": best_pt_path.name,
        "device": "0" if torch.cuda.is_available() else "cpu",
        "device_name": _get_device_display_name(0 if torch.cuda.is_available() else "cpu"),
        "img_size": int(img_size),
        "batch_size": "N/A (loaded)",
        "learning_rate": "N/A (loaded)",
        "epochs_configured": csv_meta["epochs_completed"],
        "epochs_completed": csv_meta["epochs_completed"],
        "best_epoch": csv_meta["best_epoch"],
        "best_val_acc": csv_meta["best_val_acc"],
        "best_val_loss": csv_meta["best_val_loss"],
        "train_start_time": "Đọc từ results.csv",
        "train_end_time": "Đọc từ results.csv",
        "train_time_sec": round(total_train_time_sec, 2),
        "train_time_formatted": format_duration(total_train_time_sec),
        "avg_epoch_time_sec": round(avg_epoch_time_sec, 2),
        "avg_epoch_time_formatted": format_duration(avg_epoch_time_sec),
        "eval_time_sec": eval_out["eval_time_sec"],
    }
    train_summary_df = _build_training_summary_df(training_timing)

    report = None
    if save_artifacts:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if best_pt_path.resolve() != output_path.resolve():
            shutil.copy2(best_pt_path, output_path)
        if not train_log_df.empty:
            train_log_df.to_csv(out_log_dir / "member2_yolo11n_train_log.csv", index=False, encoding="utf-8-sig")
        report = save_report(
            model_name="Member2_YOLO11n",
            y_true=y_true,
            y_pred=y_pred,
            latency_ms=detailed["latency_mean_ms"],
            y_prob=y_prob,
            extra_metrics={
                "model_size_mb": round(model_size_mb, 3),
                "total_params": eval_out["total_params"],
                "epochs_completed": csv_meta["epochs_completed"],
                "best_epoch": csv_meta["best_epoch"],
                "best_val_acc": csv_meta["best_val_acc"],
                "best_val_loss": csv_meta["best_val_loss"],
                "train_time_sec": training_timing["train_time_sec"],
                "train_time_formatted": training_timing["train_time_formatted"],
                "avg_epoch_time_sec": training_timing["avg_epoch_time_sec"],
                "eval_time_sec": eval_out["eval_time_sec"],
                "balanced_accuracy": detailed["balanced_accuracy"],
                "specificity": detailed["specificity"],
                "macro_f1": detailed["macro_f1"],
                "weighted_f1": detailed["weighted_f1"],
                "pr_auc": detailed["pr_auc"],
                "mcc": detailed["mcc"],
                "fpr": detailed["fpr"],
                "fnr": detailed["fnr"],
                "latency_median_ms": detailed["latency_median_ms"],
                "latency_p95_ms": detailed["latency_p95_ms"],
            },
            report_dir=out_log_dir,
        )

    return {
        "run_dir": run_dir,
        "model_path": best_pt_path,
        "history": history,
        "train_log_df": train_log_df,
        "train_log_lines": [],
        "training_timing": training_timing,
        "train_summary_df": train_summary_df,
        "detailed_metrics": detailed,
        "metrics_summary_df": detailed["metrics_summary_df"],
        "per_class_df": detailed["per_class_df"],
        "latencies_ms": latencies_ms,
        "test_samples": eval_out["test_samples"],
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
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--weights", type=str, default="yolo11n-cls.pt")
    args = parser.parse_args()

    res = train_yolo_model(
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        patience=args.patience,
        pretrained_weights=args.weights,
    )
    print("\n--- TÓM TẮT THỜI GIAN HUẤN LUYỆN ---")
    print(res["train_summary_df"].to_string(index=False))
    print("\n--- BẢNG THƯỚC ĐO ĐÁNH GIÁ CHÍNH ---")
    print(res["metrics_summary_df"].to_string(index=False))
    print("\n--- CLASSIFICATION REPORT ---")
    print(res["classification_report"])


if __name__ == "__main__":
    main()
