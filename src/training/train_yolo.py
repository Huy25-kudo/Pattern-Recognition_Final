"""
================================================================================
[HƯỚNG DẪN THÀNH VIÊN PHỤ TRÁCH MODEL 2 — YOLO11n-cls (CHỐNG SHORTCUT & TỔNG QUÁT HÓA)]
================================================================================
1. Điều kiện trước khi chạy:
   - Đã có thư mục `data/images_rgb/{train,val,test}/{0_alert,1_drowsy}/`
     (được tạo từ `01_prepare_data.ipynb` hoặc `python -m src.training.prepare_dataset --rebuild-yolo-only`).
2. Các cải tiến cốt lõi khắc phục lỗi tổng quát hóa theo người (Subject-Disjoint):
   - Đầu vào Eye-Mouth Focused Grayscale 4-Grid 224x224 (bỏ ô Full-Face gây học thuộc danh tính,
     chuyển Grayscale + Per-Tile Z-Score khử ánh đèn vàng/trắng và màu da).
   - Subject-Balanced Strided Sampling: loại subject đơn lớp (`f`, `t`) khỏi train và cân bằng
     chính xác 50% Alert / 50% Drowsy cho từng subject (I(Identity; Label) = 0), giảm lặp frame.
   - Per-Tile Anti-Shortcut Augmentation: affine riêng từng ô (không viền đen, không méo lưới),
     random blur/downscale/sharpen (khử shortcut độ sắc nét clip), gamma/contrast/noise jitter.
   - Regularization & Calibration: Label Smoothing (0.1), Dropout (0.5), Weight Decay (0.01),
     LR thấp (1.5e-4) + Warmup ngắn (1.0 epoch).
   - Chọn Best Checkpoint theo Subject-wise Val Metric (`0.7 * Subject ROC-AUC + 0.3 * Subject Balanced Acc`)
     thay vì raw Top-1 Acc vốn bị 1 subject có shortcut chi phối.
3. File xuất chuẩn (KHÔNG ĐỔI để Backend & Frontend nạp nóng tự động):
   - Trọng số: `saved_models/member2_yolo.pt`
   - Báo cáo : `reports/member2_yolo11n_report.json`
================================================================================
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import math
import os
from pathlib import Path
import platform
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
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
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_FOLDER_NAMES,
    IMAGES_RGB_DIR,
    MEMBER2_MODEL_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORT_DIR,
    SPLITS_CSV,
    TABULAR_CSV,
    YOLO_IMG_SIZE,
)
from src.data_loader import get_image_paths
from src.preprocessing.yolo_preprocessor import flip_multi_roi_grid_horizontal
from src.training.prepare_dataset import extract_subject_id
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


def _load_image_to_subject_map(tabular_csv: Path = TABULAR_CSV) -> Dict[str, str]:
    """Đọc ánh xạ `image_file -> subject_id` từ `data/tabular/features.csv`."""
    p = Path(tabular_csv)
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p, usecols=["image_file", "subject_id"])
        return dict(zip(df["image_file"].astype(str), df["subject_id"].astype(str)))
    except Exception:
        return {}


def _extract_train_loss(tloss: Any) -> float:
    """Trích xuất giá trị scalar train_loss từ `trainer.tloss` (hỗ trợ cả dict của Ultralytics 8.4+)."""
    if tloss is None:
        return float("nan")
    try:
        if isinstance(tloss, dict):
            if not tloss:
                return float("nan")
            val = tloss.get("loss", next(iter(tloss.values())))
            return float(val.item() if hasattr(val, "item") else val)
        if hasattr(tloss, "item"):
            return float(tloss.item())
        return float(np.mean(tloss))
    except Exception:
        return float("nan")


def parse_yolo_results_csv(
    results_csv: Path,
    subject_epoch_metrics: Optional[Dict[int, Dict[str, float]]] = None,
    best_epoch_override: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, List[float]], Dict[str, Any]]:
    """
    Đọc file `results.csv` của Ultralytics YOLO classification (và bổ sung Subject-wise Val metrics nếu có).
    """
    empty_df = pd.DataFrame(
        columns=[
            "epoch",
            "train_loss",
            "val_loss",
            "val_acc_top1",
            "val_acc_top5",
            "val_subj_auc",
            "val_subj_bacc",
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
        "val_subj_auc": [],
        "val_subj_bacc": [],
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
        "best_val_subj_auc": None,
        "best_val_subj_bacc": None,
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

    subj_auc_list = []
    subj_bacc_list = []
    for ep in epochs_col.tolist():
        if subject_epoch_metrics and int(ep) in subject_epoch_metrics:
            subj_auc_list.append(float(subject_epoch_metrics[int(ep)].get("val_subj_auc", np.nan)))
            subj_bacc_list.append(float(subject_epoch_metrics[int(ep)].get("val_subj_bacc", np.nan)))
        elif "val_subj_auc" in res_df.columns:
            idx_row = epochs_col[epochs_col == ep].index[0]
            subj_auc_list.append(float(res_df.loc[idx_row, "val_subj_auc"]))
            subj_bacc_list.append(float(res_df.loc[idx_row, "val_subj_bacc"]) if "val_subj_bacc" in res_df.columns else np.nan)
        else:
            subj_auc_list.append(np.nan)
            subj_bacc_list.append(np.nan)

    train_log_df = pd.DataFrame(
        {
            "epoch": epochs_col,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc_top1": val_acc1,
            "val_acc_top5": val_acc5,
            "val_subj_auc": subj_auc_list,
            "val_subj_bacc": subj_bacc_list,
            "lr": lr_col,
            "epoch_time_sec": epoch_time,
            "cumulative_time_sec": cum_time,
        }
    )

    best_idx = 0
    if best_epoch_override is not None and int(best_epoch_override) in train_log_df["epoch"].values:
        best_idx = int(train_log_df.index[train_log_df["epoch"] == int(best_epoch_override)][0])
    elif not train_log_df["val_subj_auc"].isna().all():
        score_s = 0.7 * train_log_df["val_subj_auc"].fillna(0.0) + 0.3 * train_log_df["val_subj_bacc"].fillna(0.0)
        best_idx = int(score_s.idxmax())
    elif not train_log_df["val_acc_top1"].isna().all():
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
        "val_subj_auc": train_log_df["val_subj_auc"].tolist(),
        "val_subj_bacc": train_log_df["val_subj_bacc"].tolist(),
        "train_acc": [float("nan")] * len(train_log_df),
        "lr": train_log_df["lr"].tolist(),
        "epoch_time_sec": train_log_df["epoch_time_sec"].tolist(),
        "cumulative_time_sec": train_log_df["cumulative_time_sec"].tolist(),
    }

    csv_total_time = float(cum_time.iloc[-1]) if len(cum_time) > 0 else 0.0
    avg_ep_time = float(epoch_time.mean()) if len(epoch_time) > 0 else 0.0

    best_s_auc = train_log_df.loc[best_idx, "val_subj_auc"]
    best_s_bacc = train_log_df.loc[best_idx, "val_subj_bacc"]

    meta = {
        "epochs_completed": int(len(train_log_df)),
        "best_epoch": int(train_log_df.loc[best_idx, "epoch"]),
        "best_val_acc": round(float(train_log_df.loc[best_idx, "val_acc_top1"]), 5),
        "best_val_loss": round(float(train_log_df.loc[best_idx, "val_loss"]), 5),
        "best_val_subj_auc": round(float(best_s_auc), 5) if pd.notna(best_s_auc) else None,
        "best_val_subj_bacc": round(float(best_s_bacc), 5) if pd.notna(best_s_bacc) else None,
        "csv_total_time_sec": round(csv_total_time, 2),
        "avg_epoch_time_sec": round(avg_ep_time, 2),
    }

    return train_log_df, history, meta


def compute_per_subject_metrics(
    samples: Sequence[Tuple[Path, int]],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float],
    tabular_csv: Path = TABULAR_CSV,
) -> Dict[str, Any]:
    """
    Tính bảng hiệu năng chi tiết theo từng `subject_id` trên tập Val/Test
    để phát hiện sớm hiện tượng học thuộc danh tính hoặc đảo ngược phiên quay.
    """
    img_to_subj = _load_image_to_subject_map(tabular_csv)
    if not img_to_subj or len(samples) != len(y_true):
        empty_df = pd.DataFrame(
            columns=[
                "Subject",
                "Tổng mẫu",
                "Tỉnh táo",
                "Buồn ngủ",
                "Accuracy",
                "Balanced Acc",
                "F1 (Buồn ngủ)",
                "ROC-AUC",
                "Mean P(Alert)",
                "Mean P(Drowsy)",
            ]
        )
        return {
            "per_subject_df": empty_df,
            "subject_mean_acc": None,
            "subject_mean_bacc": None,
            "subject_mean_auc": None,
        }

    subjs = [img_to_subj.get(Path(p).name, "unknown") for p, _ in samples]
    df = pd.DataFrame(
        {
            "subj": subjs,
            "y_true": np.asarray(y_true, dtype=int),
            "y_pred": np.asarray(y_pred, dtype=int),
            "y_prob": np.asarray(y_prob, dtype=float),
        }
    )

    rows = []
    accs, baccs, aucs = [], [], []
    for sid, g in df.groupby("subj"):
        g0 = g[g["y_true"] == 0]
        g1 = g[g["y_true"] == 1]
        acc_s = float(accuracy_score(g["y_true"], g["y_pred"]))
        bacc_s = (
            float(balanced_accuracy_score(g["y_true"], g["y_pred"]))
            if g["y_true"].nunique() > 1
            else acc_s
        )
        f1_s = float(f1_score(g["y_true"], g["y_pred"], zero_division=0))
        auc_s = float(roc_auc_score(g["y_true"], g["y_prob"])) if g["y_true"].nunique() > 1 else float("nan")

        accs.append(acc_s)
        baccs.append(bacc_s)
        if not np.isnan(auc_s):
            aucs.append(auc_s)

        rows.append(
            {
                "Subject": sid,
                "Tổng mẫu": int(len(g)),
                "Tỉnh táo": int(len(g0)),
                "Buồn ngủ": int(len(g1)),
                "Accuracy": round(acc_s, 4),
                "Balanced Acc": round(bacc_s, 4),
                "F1 (Buồn ngủ)": round(f1_s, 4),
                "ROC-AUC": round(auc_s, 4) if not np.isnan(auc_s) else None,
                "Mean P(Alert)": round(float(g0["y_prob"].mean()), 4) if len(g0) else None,
                "Mean P(Drowsy)": round(float(g1["y_prob"].mean()), 4) if len(g1) else None,
            }
        )

    per_subject_df = pd.DataFrame(rows).sort_values("Subject").reset_index(drop=True)
    return {
        "per_subject_df": per_subject_df,
        "subject_mean_acc": round(float(np.mean(accs)), 4) if accs else None,
        "subject_mean_bacc": round(float(np.mean(baccs)), 4) if baccs else None,
        "subject_mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
    }


def compute_detailed_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float],
    latencies_ms: Sequence[float],
    model_size_mb: Optional[float] = None,
    total_params: Optional[int] = None,
    train_time_sec: Optional[float] = None,
    subject_mean_auc: Optional[float] = None,
    subject_mean_bacc: Optional[float] = None,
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
    ]
    if subject_mean_auc is not None:
        summary_rows.append(
            ("Subject-wise Mean ROC-AUC", f"{subject_mean_auc:.4f}", "Trung bình ROC-AUC đều trên từng người mới (chống ảo shortcut)")
        )
    if subject_mean_bacc is not None:
        summary_rows.append(
            ("Subject-wise Mean Balanced Acc", f"{subject_mean_bacc:.4f} ({subject_mean_bacc * 100:.2f}%)", "Trung bình Balanced Accuracy đều trên từng người mới")
        )
    summary_rows.extend(
        [
            ("Confusion Matrix (TN / FP / FN / TP)", f"TN={tn} | FP={fp} | FN={fn} | TP={tp}", "Chi tiết dự đoán đúng/sai"),
            ("False Positive Rate (FPR)", f"{fpr:.4f} ({fpr * 100:.2f}%)", "Tỷ lệ báo động giả (Tỉnh táo bị đoán nhầm Buồn ngủ)"),
            ("False Negative Rate (FNR)", f"{fnr:.4f} ({fnr * 100:.2f}%)", "Tỷ lệ bỏ sót buồn ngủ (càng thấp càng an toàn)"),
            ("Inference Latency (Mean / Median / P95)", f"{lat_mean:.2f} / {lat_median:.2f} / {lat_p95:.2f} ms", "Thời gian suy luận trên 1 ảnh khuôn mặt"),
            ("Throughput (FPS)", f"{fps:.1f} FPS", "Số khung hình xử lý trung bình mỗi giây"),
        ]
    )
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
        "subject_mean_auc": subject_mean_auc,
        "subject_mean_bacc": subject_mean_bacc,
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


class LabelSmoothingClassificationLoss:
    """Cross-Entropy với Label Smoothing giúp giảm Overconfidence và hiệu chuẩn xác suất."""

    def __init__(self, smoothing: float = 0.1, model: Optional[torch.nn.Module] = None) -> None:
        self.smoothing = float(smoothing)
        w = getattr(model, "class_weights", None) if model is not None else None
        self.class_weights = None if w is None else w.to(next(model.parameters()))

    def __call__(self, preds: Any, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        loss = F.cross_entropy(
            preds,
            batch["cls"],
            weight=self.class_weights,
            label_smoothing=self.smoothing,
            reduction="mean",
        )
        return loss, {"loss": loss.detach()}


class TileSafeRandomHorizontalFlip:
    """Lật ngang an toàn cho ảnh Eye-Mouth 4-Grid (PIL Image)."""

    def __init__(self, p: float = 0.5, dual_eyelid_br: bool = True) -> None:
        self.p = float(p)
        self.dual_eyelid_br = bool(dual_eyelid_br)

    def __call__(self, img: Any) -> Any:
        if random.random() >= self.p:
            return img
        arr = np.asarray(img)
        flipped = flip_multi_roi_grid_horizontal(arr, dual_eyelid_br=self.dual_eyelid_br)
        return Image.fromarray(flipped)


class PerTileAntiShortcutTransform:
    """
    Pipeline Augmentation bảo toàn ranh giới 4 ô ROI và triệt tiêu shortcut phiên quay:
      - Per-Tile Anisotropic Affine (±14°, scale_x 0.92-1.12, scale_y 0.84-1.14, BORDER_REFLECT_101):
        chịu nghiêng đầu dư, biến thiên hình dáng mắt Á-Âu (mắt hẹp tự nhiên khi tỉnh) và KHÔNG viền đen.
      - Random Blur / Low-Res Webcam Downscale-Upscale (22-60px) / Unsharp: triệt tiêu shortcut độ sắc nét clip.
      - Gamma + Contrast + Brightness + Gaussian Noise + Local Eye-Socket Shadow: triệt tiêu shortcut ánh sáng.
      - Tile-Safe Horizontal Flip (p=0.5) + Random Erasing (giả lập gọng kính/bóng che).
    """

    def __init__(
        self,
        img_size: int = YOLO_IMG_SIZE,
        erasing: float = 0.25,
        dual_eyelid_br: bool = True,
    ) -> None:
        import torchvision.transforms as T

        self.img_size = int(img_size)
        self.erasing = float(erasing)
        self.dual_eyelid_br = bool(dual_eyelid_br)
        self._to_tensor = T.ToTensor()
        self._random_erasing = T.RandomErasing(p=1.0, scale=(0.02, 0.10), ratio=(0.3, 3.3), inplace=True)

    @staticmethod
    def _add_local_shadow(t: np.ndarray) -> np.ndarray:
        """Giả lập bóng tối hốc mắt / lệch sáng cục bộ để tránh nhầm hốc mắt tối với nhắm mắt."""
        h, w = t.shape[:2]
        if random.random() < 0.5:
            if random.random() < 0.5:
                grad = np.linspace(random.uniform(0.55, 0.85), random.uniform(1.05, 1.30), h, dtype=np.float32)[:, None, None]
            else:
                grad = np.linspace(random.uniform(0.55, 0.85), random.uniform(1.05, 1.30), w, dtype=np.float32)[None, :, None]
            if random.random() < 0.5:
                grad = grad[::-1] if grad.shape[0] > 1 else grad[:, ::-1]
        else:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cy = random.uniform(0.15, 0.85) * h
            cx = random.uniform(0.15, 0.85) * w
            dist = np.sqrt(((yy - cy) / h) ** 2 + ((xx - cx) / w) ** 2)
            strength = random.uniform(-0.42, 0.35)
            grad = np.clip(1.0 + strength * np.exp(-3.5 * (dist ** 2)), 0.50, 1.40)[..., None]
        return np.clip(t.astype(np.float32) * grad, 0.0, 255.0).astype(np.uint8)

    def _augment_region(self, t: np.ndarray) -> np.ndarray:
        """Áp dụng affine + bóng tối cục bộ + blur/sharpness + gamma/noise độc lập cho 1 vùng ROI."""
        rh, rw = t.shape[:2]
        # 1. Per-region anisotropic affine (±14° chịu nghiêng đầu dư + biến thiên tỷ lệ dọc/ngang)
        if random.random() < 0.78:
            ang = random.uniform(-14.0, 14.0)
            sx = random.uniform(0.92, 1.12)
            sy = random.uniform(0.84, 1.14)
            tx = random.uniform(-0.06, 0.06) * rw
            ty = random.uniform(-0.06, 0.06) * rh
            cx, cy = rw / 2.0, rh / 2.0
            rad = math.radians(ang)
            c_a, s_a = math.cos(rad), math.sin(rad)
            a00, a01 = c_a * sx, -s_a * sy
            a10, a11 = s_a * sx, c_a * sy
            mat = np.array(
                [
                    [a00, a01, cx - (a00 * cx + a01 * cy) + tx],
                    [a10, a11, cy - (a10 * cx + a11 * cy) + ty],
                ],
                dtype=np.float32,
            )
            t = cv2.warpAffine(t, mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        # 2. Giả lập bóng tối hốc mắt / lệch sáng hướng (giảm FPR trên mắt tối)
        if random.random() < 0.55:
            t = self._add_local_shadow(t)

        # 3. Phá vỡ shortcut độ sắc nét / giả lập webcam laptop độ phân giải mềm
        r_blur = random.random()
        if r_blur < 0.30:
            k = random.choice([3, 5])
            t = cv2.GaussianBlur(t, (k, k), sigmaX=random.uniform(0.4, 1.8))
        elif r_blur < 0.60:
            ds_w = random.randint(22, max(24, min(60, rw)))
            ds_h = random.randint(max(14, min(22, rh)), max(16, min(60, rh)))
            t = cv2.resize(
                cv2.resize(t, (ds_w, ds_h), interpolation=cv2.INTER_AREA),
                (rw, rh),
                interpolation=cv2.INTER_LINEAR,
            )
        elif r_blur < 0.72:
            blurred = cv2.GaussianBlur(t, (0, 0), sigmaX=1.0)
            t = cv2.addWeighted(t, 1.35, blurred, -0.35, 0)

        # 4. Gamma + Contrast + Brightness jitter
        if random.random() < 0.85:
            f = t.astype(np.float32) / 255.0
            gamma = random.uniform(0.65, 1.50)
            f = np.power(np.clip(f, 1e-4, 1.0), gamma)
            alpha = random.uniform(0.75, 1.30)
            beta = random.uniform(-0.12, 0.12)
            f = np.clip((f - 0.5) * alpha + 0.5 + beta, 0.0, 1.0)
            t = (f * 255.0).astype(np.uint8)

        # 5. Nhiễu cảm biến nhẹ
        if random.random() < 0.30:
            noise = np.random.normal(0.0, random.uniform(3.0, 10.0), t.shape)
            t = np.clip(t.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

        return t

    def __call__(self, img: Any) -> torch.Tensor:
        if img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)

        if random.random() < 0.5:
            arr = flip_multi_roi_grid_horizontal(arr, dual_eyelid_br=self.dual_eyelid_br)

        h, w = arr.shape[:2]
        hh, hw = h // 2, w // 2
        tl = self._augment_region(arr[:hh, :hw])
        tr = self._augment_region(arr[:hh, hw:])
        bl = self._augment_region(arr[hh:, :hw])
        br_raw = arr[hh:, hw:]
        if self.dual_eyelid_br:
            # Xoay/biến đổi RIÊNG từng dải mí trên (mắt trái) và dưới (mắt phải) để không trộn ranh giới giữa 2 mí
            mid = br_raw.shape[0] // 2
            br_top = self._augment_region(br_raw[:mid])
            br_bot = self._augment_region(br_raw[mid:])
            br = np.vstack([br_top, br_bot])
        else:
            br = self._augment_region(br_raw)

        grid_out = np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])])
        tensor = self._to_tensor(Image.fromarray(grid_out))
        if self.erasing > 0.0 and random.random() < self.erasing:
            tensor = self._random_erasing(tensor)
        return tensor


def _build_multi_roi_train_transforms(
    img_size: int = YOLO_IMG_SIZE,
    erasing: float = 0.25,
    dual_eyelid_br: bool = True,
) -> Any:
    return PerTileAntiShortcutTransform(
        img_size=img_size,
        erasing=erasing,
        dual_eyelid_br=dual_eyelid_br,
    )


def _build_subject_balanced_dataset(
    data_dir: Path,
    work_dir: Path,
    tabular_csv: Path = TABULAR_CSV,
    per_subj_per_cls: int = 180,
    drop_single_class: bool = True,
    clean_train_noise: bool = True,
    min_subject_signal_auc: float = 0.65,
    alert_ear_quantile: float = 0.05,
    drowsy_ear_quantile: float = 0.50,
    yawn_mar_threshold: float = 0.08,
    max_yawn_share: float = 0.30,
) -> Tuple[Path, Dict[str, Any]]:
    """
    Tạo view huấn luyện cân bằng theo Subject + Lọc nhiễu nhãn cấp video + Oversampling mẫu ngáp (CHỈ trên tập `train`):
      - Loại subject đơn lớp (vd `f`, `t`) và subject nhiễu nặng không có tín hiệu mắt/ngáp (`i`, `x`).
      - Nới nhẹ lọc Alert (giữ `1 - alert_ear_quantile` = 88% EAR cao nhất & `MAR < 0.12`):
        chỉ loại frame chớp mắt thật, giữ lại người mắt nhỏ tự nhiên để cải thiện Specificity.
      - Oversampling mẫu ngáp: dành hạn mức tối đa `max_yawn_share` (30%) số mẫu Drowsy của từng subject
        cho các frame ngáp (`MAR >= 0.08`) giúp ô Miệng học nhận diện ngáp thực sự.
      - Tập `val` giữ nguyên 100% ảnh gốc từ `data_dir/val`, tập `test` TUYỆT ĐỐI KHÔNG bị chạm tới.
    """
    if not Path(tabular_csv).exists():
        return data_dir, {"enabled": False, "reason": "features.csv not found"}

    tab = pd.read_csv(tabular_csv)
    if "subject_id" not in tab.columns or "image_file" not in tab.columns:
        return data_dir, {"enabled": False, "reason": "missing subject_id/image_file"}

    if work_dir.exists():
        try:
            shutil.rmtree(work_dir)
        except OSError:
            work_dir = work_dir.parent / f"{work_dir.name}_{int(time.time() * 1000)}"
    for sp in ("train", "val"):
        for cf in CLASS_FOLDER_NAMES.values():
            (work_dir / sp / cf).mkdir(parents=True, exist_ok=True)

    tr_df = tab[tab["split"] == "train"].copy()
    tr_df["_idx"] = tr_df["image_file"].astype(str).str.replace(".jpg", "", regex=False).astype(int)
    tr_df = tr_df.sort_values("_idx")

    dropped_single: List[str] = []
    dropped_noisy: List[str] = []
    used_subjs: List[str] = []
    n_train = 0
    n_yawn_total = 0
    has_ear_mar = "EAR_avg" in tr_df.columns and "MAR" in tr_df.columns

    for sid, g in tr_df.groupby("subject_id"):
        g0 = g[g["label"] == 0].copy()
        g1 = g[g["label"] == 1].copy()
        if drop_single_class and (len(g0) == 0 or len(g1) == 0):
            dropped_single.append(str(sid))
            continue

        if clean_train_noise and has_ear_mar and len(g0) > 0 and len(g1) > 0:
            auc_ear = float(roc_auc_score(g["label"], -g["EAR_avg"]))
            auc_mar = float(roc_auc_score(g["label"], g["MAR"]))
            if max(auc_ear, auc_mar) < min_subject_signal_auc:
                dropped_noisy.append(str(sid))
                continue

        used_subjs.append(str(sid))

        # 1. Lấy mẫu Alert (nới lọc nhẹ giữ 88% EAR cao nhất & MAR < 0.12)
        if len(g0) > 0:
            if clean_train_noise and has_ear_mar:
                q_a = float(g0["EAR_avg"].quantile(alert_ear_quantile))
                g0_clean = g0[(g0["EAR_avg"] >= q_a) & (g0["MAR"] < 0.12)].sort_values("_idx")
                g0_use = g0_clean if len(g0_clean) >= 20 else g0.sort_values("_idx")
            else:
                g0_use = g0.sort_values("_idx")
            cf0 = CLASS_FOLDER_NAMES[0]
            idxs0 = np.linspace(0, len(g0_use) - 1, min(per_subj_per_cls, len(g0_use)), dtype=int)
            files0 = g0_use.iloc[idxs0]["image_file"].astype(str).tolist()
            if len(files0) < per_subj_per_cls:
                rep0 = np.linspace(0, len(files0) - 1, per_subj_per_cls, dtype=int)
                files0 = [files0[i] for i in rep0]
            for j, fn in enumerate(files0):
                src = Path(data_dir) / "train" / cf0 / fn
                if src.exists():
                    shutil.copy2(src, work_dir / "train" / cf0 / f"{sid}_0_{j:04d}_{fn}")
                    n_train += 1

        # 2. Lấy mẫu Drowsy kết hợp hạn mức Oversampling mẫu ngáp (MAR >= yawn_mar_threshold)
        if len(g1) > 0:
            cf1 = CLASS_FOLDER_NAMES[1]
            files1: List[str] = []
            if clean_train_noise and has_ear_mar:
                g1_yawn = g1[g1["MAR"] >= yawn_mar_threshold].sort_values("_idx")
                q_d = float(g1["EAR_avg"].quantile(drowsy_ear_quantile))
                g1_eye = g1[g1["EAR_avg"] <= q_d].sort_values("_idx")
                if len(g1_eye) < 20:
                    g1_eye = g1.sort_values("_idx")

                yawn_quota = (
                    min(int(round(per_subj_per_cls * max_yawn_share)), len(g1_yawn) * 2)
                    if max_yawn_share > 0 and len(g1_yawn) >= 5
                    else 0
                )
                eye_quota = per_subj_per_cls - yawn_quota

                if yawn_quota > 0:
                    yi = np.linspace(0, len(g1_yawn) - 1, min(yawn_quota, len(g1_yawn)), dtype=int)
                    yf = g1_yawn.iloc[yi]["image_file"].astype(str).tolist()
                    if len(yf) < yawn_quota:
                        rep_y = np.linspace(0, len(yf) - 1, yawn_quota, dtype=int)
                        yf = [yf[i] for i in rep_y]
                    files1.extend(yf)
                    n_yawn_total += len(yf)

                ei = np.linspace(0, len(g1_eye) - 1, min(eye_quota, len(g1_eye)), dtype=int)
                ef = g1_eye.iloc[ei]["image_file"].astype(str).tolist()
                if len(ef) < eye_quota:
                    rep_e = np.linspace(0, len(ef) - 1, eye_quota, dtype=int)
                    ef = [ef[i] for i in rep_e]
                files1.extend(ef)
            else:
                g1_use = g1.sort_values("_idx")
                idxs1 = np.linspace(0, len(g1_use) - 1, min(per_subj_per_cls, len(g1_use)), dtype=int)
                files1 = g1_use.iloc[idxs1]["image_file"].astype(str).tolist()
                if len(files1) < per_subj_per_cls:
                    rep1 = np.linspace(0, len(files1) - 1, per_subj_per_cls, dtype=int)
                    files1 = [files1[i] for i in rep1]

            for j, fn in enumerate(files1):
                src = Path(data_dir) / "train" / cf1 / fn
                if src.exists():
                    shutil.copy2(src, work_dir / "train" / cf1 / f"{sid}_1_{j:04d}_{fn}")
                    n_train += 1

    val_df = tab[tab["split"] == "val"]
    n_val = 0
    for _, row in val_df.iterrows():
        cf = CLASS_FOLDER_NAMES[int(row["label"])]
        fn = str(row["image_file"])
        src = Path(data_dir) / "val" / cf / fn
        if not src.exists():
            continue
        dst = work_dir / "val" / cf / fn
        shutil.copy2(src, dst)
        n_val += 1

    info = {
        "enabled": True,
        "clean_train_noise": bool(clean_train_noise and has_ear_mar),
        "train_images": n_train,
        "yawning_train_images": n_yawn_total,
        "val_images": n_val,
        "train_subjects_used": sorted(used_subjs),
        "train_subjects_dropped": sorted(dropped_single),
        "train_subjects_dropped_noisy": sorted(dropped_noisy),
        "per_subj_per_cls": int(per_subj_per_cls),
    }
    return work_dir, info


def _recompute_bn_stats(
    net: torch.nn.Module,
    sample_paths: Sequence[Path],
    img_size: int = YOLO_IMG_SIZE,
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    max_samples: int = 1024,
) -> None:
    """
    Cập nhật lại thống kê BatchNorm (running_mean, running_var) sau khi trung bình trọng số
    (Model Soup / SWA) bằng một lượt forward pass không gradient trên tập Train.
    """
    if not sample_paths:
        return
    bn_layers = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bn_layers:
        return

    dev = device if device is not None else next(net.parameters()).device
    orig_dtype = next(net.parameters()).dtype
    was_training = net.training
    net.to(dev).float()

    momenta: Dict[torch.nn.Module, Optional[float]] = {}
    for m in bn_layers:
        m.reset_running_stats()
        momenta[m] = m.momentum
        m.momentum = None  # Dùng cumulative moving average chính xác như torch.optim.swa_utils.update_bn

    chosen = list(sample_paths)
    if len(chosen) > max_samples:
        step_idx = np.linspace(0, len(chosen) - 1, max_samples, dtype=int)
        chosen = [chosen[i] for i in step_idx]

    net.train()
    with torch.no_grad():
        for start in range(0, len(chosen), batch_size):
            batch_imgs: List[np.ndarray] = []
            for p in chosen[start : start + batch_size]:
                im = cv2.imread(str(p))
                if im is None:
                    continue
                if im.shape[:2] != (img_size, img_size):
                    im = cv2.resize(im, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                batch_imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            if len(batch_imgs) < 2:
                continue
            arr = np.stack(batch_imgs, axis=0)
            t_in = torch.from_numpy(arr).permute(0, 3, 1, 2).to(dev, non_blocking=True).float().div_(255.0)
            _ = net(t_in)

    for m, mom in momenta.items():
        m.momentum = mom
    net.to(dtype=orig_dtype)
    if not was_training:
        net.eval()


def _build_model_soup_checkpoint(
    ckpt_paths: Sequence[Path],
    out_path: Path,
    bn_data_dir: Optional[Path] = None,
    img_size: int = YOLO_IMG_SIZE,
    device: Optional[torch.device] = None,
) -> Path:
    """
    Trung bình trọng số (Uniform Model Soup / SWA) từ top-K checkpoint Ultralytics
    kèm tái tính thống kê BatchNorm (`_recompute_bn_stats`) trên tập Train để đảm bảo tính hợp lệ toán học.
    """
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    base = copy.deepcopy(ckpts[0])
    train_sample_paths: List[Path] = []
    if bn_data_dir is not None and Path(bn_data_dir).exists():
        train_sample_paths = [p for p, _ in get_image_paths(Path(bn_data_dir), split="train")]

    for key in ("model", "ema"):
        if base.get(key) is None:
            continue
        sds = [c[key].state_dict() for c in ckpts if c.get(key) is not None]
        if not sds:
            continue
        sd_avg = {}
        for k, v in sds[0].items():
            if v.is_floating_point():
                sd_avg[k] = (sum(sd[k].float() for sd in sds) / len(sds)).to(v.dtype)
            else:
                sd_avg[k] = v
        base[key].load_state_dict(sd_avg)
        if train_sample_paths:
            _recompute_bn_stats(
                base[key],
                sample_paths=train_sample_paths,
                img_size=img_size,
                device=device,
            )
            base[key].cpu()
    torch.save(base, out_path)
    return out_path


def _predict_split_probs(
    best_model: Any,
    samples: List[Tuple[Path, int]],
    drowsy_idx: int,
    img_size: int,
    use_tta: bool = False,
    batch_size: int = 64,
    desc: str = "Suy luận YOLO11n-cls",
) -> Tuple[List[int], List[float]]:
    """Dự đoán xác suất buồn ngủ theo batch trên toàn bộ split, hỗ trợ tùy chọn Tile-Safe TTA."""
    y_true: List[int] = []
    y_prob: List[float] = []

    for start in tqdm(range(0, len(samples), batch_size), desc=desc):
        chunk = samples[start : start + batch_size]
        imgs_orig: List[np.ndarray] = []
        imgs_flip: List[np.ndarray] = []
        chunk_labels: List[int] = []

        for img_path, label in chunk:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            imgs_orig.append(bgr)
            chunk_labels.append(label)
            if use_tta:
                imgs_flip.append(flip_multi_roi_grid_horizontal(bgr, dual_eyelid_br=True))

        if not imgs_orig:
            continue

        preds_orig = best_model.predict(source=imgs_orig, imgsz=img_size, verbose=False)
        probs_orig = [float(r.probs.data[drowsy_idx].item()) for r in preds_orig]

        if use_tta:
            preds_flip = best_model.predict(source=imgs_flip, imgsz=img_size, verbose=False)
            probs_flip = [float(r.probs.data[drowsy_idx].item()) for r in preds_flip]
            probs_batch = [0.5 * (p1 + p2) for p1, p2 in zip(probs_orig, probs_flip)]
        else:
            probs_batch = probs_orig

        y_true.extend(chunk_labels)
        y_prob.extend(probs_batch)

    return y_true, y_prob


def _tune_threshold_on_val(
    best_model: Any,
    data_dir: Path,
    drowsy_idx: int,
    img_size: int,
    use_tta: bool = False,
    tabular_csv: Path = TABULAR_CSV,
) -> Tuple[float, float]:
    """
    Tìm ngưỡng xác suất tối ưu **Subject-wise Mean Balanced Accuracy** trên tập Val
    (không bị 1 subject đông mẫu chi phối như tối ưu raw F1).
    """
    val_samples = get_image_paths(data_dir, split="val")
    if not val_samples:
        return 0.5, 0.0

    y_val_true, y_val_prob = _predict_split_probs(
        best_model=best_model,
        samples=val_samples,
        drowsy_idx=drowsy_idx,
        img_size=img_size,
        use_tta=use_tta,
        desc="Tối ưu ngưỡng (Val Subject-Balanced)",
    )
    img_to_subj = _load_image_to_subject_map(tabular_csv)
    subjs = [img_to_subj.get(Path(p).name, "all") for p, _ in val_samples]

    df = pd.DataFrame(
        {
            "subj": subjs,
            "y": np.asarray(y_val_true, dtype=int),
            "p": np.asarray(y_val_prob, dtype=float),
        }
    )

    best_th = 0.50
    best_score = -1.0
    for th in np.linspace(0.38, 0.72, 35):
        s_baccs = []
        s_specs = []
        for _, g in df.groupby("subj"):
            if g["y"].nunique() > 1:
                pred_g = (g["p"] >= th).astype(int)
                s_baccs.append(float(balanced_accuracy_score(g["y"], pred_g)))
                g0 = g[g["y"] == 0]
                if len(g0) > 0:
                    s_specs.append(float((g0["p"] < th).mean()))
        raw_bacc = float(np.mean(s_baccs)) if s_baccs else float(balanced_accuracy_score(df["y"], (df["p"] >= th).astype(int)))
        mean_spec = float(np.mean(s_specs)) if s_specs else float((df[df["y"] == 0]["p"] < th).mean())
        # Tránh ngưỡng quá thấp làm sập Specificity (báo động giả tràn lan khi tỉnh)
        spec_penalty = 0.25 * max(0.0, 0.58 - mean_spec)
        score = raw_bacc - spec_penalty
        if score > best_score or (abs(score - best_score) < 1e-6 and abs(th - 0.5) < abs(best_th - 0.5)):
            best_score = score
            best_th = float(th)
    return round(best_th, 3), round(best_score, 4)


def _evaluate_yolo_on_test(
    best_pt_path: Path,
    data_dir: Path,
    img_size: int,
    use_tta: bool = False,
    tune_threshold: bool = False,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Chạy đánh giá trọng số `best_pt_path` trên tập Test đồng bộ:
      - Tùy chọn tối ưu ngưỡng theo Subject-Balanced trên tập `val` (`tune_threshold`).
      - Tùy chọn Tile-Safe TTA (`use_tta`, mặc định False vì nhanh hơn và ổn định hơn).
      - Đo độ trễ suy luận 1 khung hình thực tế (single-frame latency) trên 250 mẫu.
    """
    from ultralytics import YOLO

    eval_t0 = time.perf_counter()
    best_model = YOLO(str(best_pt_path))
    total_params = sum(p.numel() for p in best_model.model.parameters())
    trainable_params = sum(p.numel() for p in best_model.model.parameters() if p.requires_grad)

    drowsy_idx = _resolve_drowsy_idx(best_model.names)

    val_tuned_score: Optional[float] = None
    used_threshold = float(threshold)
    if tune_threshold:
        used_threshold, val_tuned_score = _tune_threshold_on_val(
            best_model=best_model,
            data_dir=data_dir,
            drowsy_idx=drowsy_idx,
            img_size=img_size,
            use_tta=use_tta,
        )

    test_samples = get_image_paths(data_dir, split="test")
    y_true, y_prob = _predict_split_probs(
        best_model=best_model,
        samples=test_samples,
        drowsy_idx=drowsy_idx,
        img_size=img_size,
        use_tta=use_tta,
        desc="Đánh giá YOLO11n-cls (Test + TTA)" if use_tta else "Đánh giá YOLO11n-cls (Test)",
    )
    y_pred = [int(p >= used_threshold) for p in y_prob]

    # Đo độ trễ thực tế từng khung hình (giống Web App real-time)
    n_bench = min(250, len(test_samples))
    bench_imgs = [cv2.imread(str(test_samples[i][0])) for i in range(n_bench)]
    bench_imgs = [im for im in bench_imgs if im is not None]
    latencies_ms: List[float] = []
    for img_bgr in bench_imgs:
        src = [img_bgr, flip_multi_roi_grid_horizontal(img_bgr, dual_eyelid_br=True)] if use_tta else img_bgr
        t0 = time.perf_counter()
        _ = best_model.predict(source=src, imgsz=img_size, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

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
        "threshold_used": used_threshold,
        "val_tuned_score": val_tuned_score,
        "use_tta": use_tta,
    }


def _build_training_summary_df(training_timing: Dict[str, Any]) -> pd.DataFrame:
    best_ep = training_timing.get("best_epoch", "N/A")
    best_s_auc = training_timing.get("best_val_subj_auc")
    best_desc = (
        f"Epoch {best_ep} (Val Subj-AUC = {best_s_auc}, Val Acc = {training_timing.get('best_val_acc', 'N/A')}, Val Loss = {training_timing.get('best_val_loss', 'N/A')})"
        if best_s_auc is not None
        else f"Epoch {best_ep} (Val Acc = {training_timing.get('best_val_acc', 'N/A')}, Val Loss = {training_timing.get('best_val_loss', 'N/A')})"
    )
    rows = [
        ("Mô hình Pretrained", str(training_timing.get("pretrained_weights", "N/A"))),
        ("Thiết bị huấn luyện", str(training_timing.get("device_name", "N/A"))),
        ("Kích thước ảnh đầu vào", f"{training_timing.get('img_size', YOLO_IMG_SIZE)} x {training_timing.get('img_size', YOLO_IMG_SIZE)} (Eye-Mouth Gray 4-Grid)"),
        ("Batch Size / Learning Rate", f"{training_timing.get('batch_size', 'N/A')} / {training_timing.get('learning_rate', 'N/A')}"),
        ("Regularization", f"dropout={training_timing.get('dropout', 'N/A')}, wd={training_timing.get('weight_decay', 'N/A')}, label_smoothing={training_timing.get('label_smoothing', 'N/A')}"),
        ("Số Epoch (Hoàn thành / Cấu hình)", f"{training_timing.get('epochs_completed', 0)} / {training_timing.get('epochs_configured', 'N/A')}"),
        ("Best Epoch (chọn theo Val Subject-wise)", best_desc),
        ("Ngưỡng quyết định / TTA", f"threshold={training_timing.get('threshold_used', 0.50)} | TTA={training_timing.get('use_tta', False)}"),
        ("Thời điểm bắt đầu train", str(training_timing.get("train_start_time", "N/A"))),
        ("Thời điểm kết thúc train", str(training_timing.get("train_end_time", "N/A"))),
        ("Tổng thời gian huấn luyện", f"{training_timing.get('train_time_formatted', 'N/A')} ({training_timing.get('train_time_sec', 0.0):.2f} giây)"),
        ("Thời gian trung bình / Epoch", f"{training_timing.get('avg_epoch_time_formatted', 'N/A')} ({training_timing.get('avg_epoch_time_sec', 0.0):.2f} giây)"),
        ("Thời gian đánh giá tập Test", f"{format_duration(training_timing.get('eval_time_sec', 0.0))} ({training_timing.get('eval_time_sec', 0.0):.2f} giây)"),
    ]
    return pd.DataFrame(rows, columns=["Thông số huấn luyện", "Giá trị"])


def check_split_subject_leakage(splits_csv: Path = SPLITS_CSV) -> Dict[str, Any]:
    """
    Kiểm tra rò rỉ dữ liệu theo người (subject leakage) giữa 3 tập train/val/test
    từ `data/splits.csv`. Trả về số lượng subject mỗi tập và danh sách subject bị trùng.
    """
    if not Path(splits_csv).exists():
        return {"checked": False, "has_leakage": False, "overlaps": {}}

    df = pd.read_csv(splits_csv)
    if "image_path" not in df.columns or "split" not in df.columns:
        return {"checked": False, "has_leakage": False, "overlaps": {}}

    if "subject_id" not in df.columns:
        df["subject_id"] = df["image_path"].apply(extract_subject_id)

    split_subjs = {
        sp: set(df[df["split"] == sp]["subject_id"].astype(str).unique())
        for sp in ("train", "val", "test")
    }
    ov_tv = sorted(split_subjs["train"] & split_subjs["val"])
    ov_tt = sorted(split_subjs["train"] & split_subjs["test"])
    ov_vt = sorted(split_subjs["val"] & split_subjs["test"])
    has_leakage = bool(ov_tv or ov_tt or ov_vt)

    return {
        "checked": True,
        "has_leakage": has_leakage,
        "counts": {sp: len(s) for sp, s in split_subjs.items()},
        "subjects": {sp: sorted(s) for sp, s in split_subjs.items()},
        "overlaps": {
            "train_val": ov_tv,
            "train_test": ov_tt,
            "val_test": ov_vt,
        },
    }


def train_yolo_model(
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1.5e-4,
    pretrained_weights: str = "yolo11n-cls.pt",
    patience: int = 8,
    dropout: float = 0.5,
    weight_decay: float = 1e-2,
    label_smoothing: float = 0.1,
    warmup_epochs: float = 1.0,
    freeze: Optional[int] = None,
    optimizer: str = "AdamW",
    erasing: float = 0.25,
    subject_balanced: bool = True,
    per_subj_per_cls: int = 180,
    drop_single_class_train: bool = True,
    clean_train_noise: bool = True,
    alert_ear_quantile: float = 0.05,
    drowsy_ear_quantile: float = 0.50,
    max_yawn_share: float = 0.30,
    use_model_soup: bool = True,
    soup_top_k: int = 3,
    use_multi_roi_aug: bool = True,
    use_tta: bool = True,
    tune_threshold: bool = True,
    threshold: float = 0.50,
    img_size: int = YOLO_IMG_SIZE,
    data_dir: Path = IMAGES_RGB_DIR,
    output_path: Path = MEMBER2_MODEL_PATH,
    device: Optional[Any] = None,
    seed: int = RANDOM_SEED,
    log_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Huấn luyện YOLO11n-cls chống Shortcut trên ảnh Eye-Mouth Grayscale 4-Grid 224x224:
      - Subject-Balanced Strided Sampling (P(Drowsy | Subject) = 0.50, loại subject đơn lớp).
      - Per-Tile Anti-Shortcut Augmentation (không viền đen, khử blur/sharpness/lighting shift).
      - Label Smoothing + Dropout 0.5 + Weight Decay 0.01.
      - Chọn Best Checkpoint theo Subject-wise Val Metric (0.7 * Subj ROC-AUC + 0.3 * Subj Balanced Acc).
      - Xuất đầy đủ log, báo cáo JSON và bảng đánh giá theo từng Subject trên tập Test.
    """
    from ultralytics import YOLO

    set_seed(seed)
    target_device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    device_name = _get_device_display_name(target_device)

    out_log_dir = Path(log_dir) if log_dir is not None else REPORT_DIR
    out_log_dir.mkdir(parents=True, exist_ok=True)

    leakage_info = check_split_subject_leakage()
    img_to_subj = _load_image_to_subject_map()

    balanced_info: Dict[str, Any] = {"enabled": False}
    train_data_dir = Path(data_dir)
    bal_work_dir: Optional[Path] = None
    if subject_balanced:
        runs_yolo_root = PROJECT_ROOT / "runs_yolo"
        bal_work_dir = runs_yolo_root / f"_balanced_yolo_ds_{os.getpid()}_{int(time.time() * 1000)}"
        train_data_dir, balanced_info = _build_subject_balanced_dataset(
            data_dir=Path(data_dir),
            work_dir=bal_work_dir,
            per_subj_per_cls=per_subj_per_cls,
            drop_single_class=drop_single_class_train,
            clean_train_noise=clean_train_noise,
            alert_ear_quantile=alert_ear_quantile,
            drowsy_ear_quantile=drowsy_ear_quantile,
            max_yawn_share=max_yawn_share,
        )
        if balanced_info.get("enabled"):
            bal_work_dir = train_data_dir

    train_start_wall = datetime.now()
    train_t0 = time.perf_counter()
    epoch_t0 = [train_t0]
    live_logs: List[str] = []

    header_lines = [
        "=" * 92,
        f"[START] HUẤN LUYỆN MODEL 2 — YOLO11-CLS ANTI-SHORTCUT ({pretrained_weights})",
        f"  Thời gian bắt đầu : {train_start_wall.strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Thiết bị          : {device_name}",
        (
            f"  Cấu hình          : epochs={epochs}, batch={batch_size}, opt={optimizer}, "
            f"lr0={learning_rate}, dropout={dropout}, wd={weight_decay}, ls={label_smoothing}, "
            f"warmup={warmup_epochs}, freeze={freeze}, imgsz={img_size}, patience={patience}, "
            f"tta={use_tta}, tune_th={tune_threshold}, seed={seed}"
        ),
        f"  Thư mục dữ liệu   : {data_dir}",
    ]
    if balanced_info.get("enabled"):
        n_yawn = balanced_info.get("yawning_train_images", 0)
        yawn_pct = 100.0 * n_yawn / max(balanced_info["train_images"] / 2.0, 1.0)
        header_lines.append(
            f"  Subject-Balanced  : BẬT | clean_noise={balanced_info.get('clean_train_noise')} "
            f"(alert_q={alert_ear_quantile}, drowsy_q={drowsy_ear_quantile}) | "
            f"train={balanced_info['train_images']:,} ảnh ({len(balanced_info['train_subjects_used'])} subjs x 2 x {balanced_info['per_subj_per_cls']}) | "
            f"mẫu ngáp={n_yawn} ({yawn_pct:.1f}% Drowsy) | loại đơn lớp={balanced_info['train_subjects_dropped']} | loại nhiễu={balanced_info.get('train_subjects_dropped_noisy', [])}"
        )
    if leakage_info.get("checked"):
        cnt = leakage_info["counts"]
        if leakage_info["has_leakage"]:
            header_lines.append(
                "  [CẢNH BÁO DATA LEAKAGE] Phát hiện subject bị trùng giữa train/val/test! "
                "Hãy chạy: python -m src.training.prepare_dataset --resplit-only"
            )
        else:
            header_lines.append(
                f"  Kiểm tra rò rỉ    : OK (Subject-Disjoint | train={cnt['train']}, "
                f"val={cnt['val']}, test={cnt['test']} subjects, 0 trùng lặp)"
            )
    header_lines.append("=" * 92)
    for line in header_lines:
        print(line)
        live_logs.append(line)

    yolo_model = YOLO(pretrained_weights)

    subject_epoch_metrics: Dict[int, Dict[str, float]] = {}
    epoch_ckpts: List[Tuple[float, float, int, Path]] = []  # (comp_score, val_subj_auc, ep_idx, ckpt_path)
    best_subj_state: Dict[str, Any] = {
        "score": -1.0,
        "subj_auc": -1.0,
        "epoch": None,
        "path": PROJECT_ROOT / "runs_yolo" / "member2_yolo11n_cls" / "weights" / "best_subject.pt",
    }

    # Nạp sẵn tập Val vào RAM (ảnh xám 224x224 uint8 ~300MB) để chấm Subject-wise <1s/epoch, tránh lỗi DataLoader worker
    val_eval_cache: Dict[str, Any] = {"imgs": None, "ys": [], "subjs": []}
    if img_to_subj:
        raw_val_samples = get_image_paths(Path(data_dir), split="val")
        v_imgs: List[np.ndarray] = []
        v_ys: List[int] = []
        v_subjs: List[str] = []
        for vp, vlbl in raw_val_samples:
            im_g = cv2.imread(str(vp), cv2.IMREAD_GRAYSCALE)
            if im_g is None:
                continue
            if im_g.shape != (img_size, img_size):
                im_g = cv2.resize(im_g, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            v_imgs.append(im_g)
            v_ys.append(int(vlbl))
            v_subjs.append(img_to_subj.get(vp.name, "unk"))
        if v_imgs:
            val_eval_cache["imgs"] = np.stack(v_imgs, axis=0)
            val_eval_cache["ys"] = v_ys
            val_eval_cache["subjs"] = v_subjs

    def _on_train_start(trainer: Any) -> None:
        if use_multi_roi_aug:
            ds = getattr(getattr(trainer, "train_loader", None), "dataset", None)
            if ds is not None and hasattr(ds, "torch_transforms"):
                ds.torch_transforms = _build_multi_roi_train_transforms(
                    img_size=img_size,
                    erasing=erasing,
                    dual_eyelid_br=True,
                )
                msg = (
                    f"[AUGMENTATION] Per-Tile Anti-Shortcut Transforms "
                    f"(TileSafeFlip=0.5, PerTileAnisoAffine=±14°/sy0.84-1.14, LocalShadow=0.55, WebcamBlur22-60px, Gamma/Contrast/Noise, Erasing={erasing})"
                )
                print(msg)
                live_logs.append(msg)
        if label_smoothing > 0.0:
            trainer.model.criterion = LabelSmoothingClassificationLoss(
                smoothing=label_smoothing,
                model=trainer.model,
            )
            ls_msg = f"[LOSS] Kích hoạt LabelSmoothingClassificationLoss (label_smoothing={label_smoothing})"
            print(ls_msg)
            live_logs.append(ls_msg)

    yolo_model.add_callback("on_train_start", _on_train_start)

    def _on_fit_epoch_end(trainer: Any) -> None:
        ep_idx = int(getattr(trainer, "epoch", 0)) + 1
        total_ep = int(getattr(trainer, "epochs", epochs))
        metrics = getattr(trainer, "metrics", {}) or {}

        # Bỏ qua lượt final_eval sau khi kết thúc train (tránh dòng log ma Epoch N+1)
        if ep_idx > total_ep or "val/loss" not in metrics or ep_idx in subject_epoch_metrics:
            return

        now_t = time.perf_counter()
        ep_dur = now_t - epoch_t0[0]
        elapsed = now_t - train_t0
        epoch_t0[0] = now_t

        val_acc1 = float(metrics.get("metrics/accuracy_top1", float("nan")))
        val_loss = float(metrics.get("val/loss", float("nan")))
        train_loss = _extract_train_loss(getattr(trainer, "tloss", None))

        lr_dict = getattr(trainer, "lr", {}) or {}
        cur_lr = float(lr_dict.get("lr/pg0", learning_rate)) if isinstance(lr_dict, dict) else float("nan")

        # Đánh giá Subject-wise trên tập Val (in-memory, <1s) để chọn Best Checkpoint công bằng theo từng người
        val_subj_auc = float("nan")
        val_subj_bacc = float("nan")
        per_subj_str = ""
        if val_eval_cache["imgs"] is not None:
            net = trainer.ema.ema if getattr(trainer, "ema", None) is not None else trainer.model
            was_training = net.training
            net.eval()
            probs_all: List[float] = []
            v_arr = val_eval_cache["imgs"]
            with torch.no_grad():
                for start in range(0, len(v_arr), 128):
                    chunk = v_arr[start : start + 128]
                    t_ch = torch.from_numpy(chunk).to(trainer.device, non_blocking=True).float().div_(255.0)
                    t_ch = t_ch.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
                    out = net(t_ch)
                    pr = out[0] if isinstance(out, (tuple, list)) else out.softmax(1)
                    probs_all.extend(pr[:, 1].detach().cpu().numpy().tolist())
            if was_training:
                net.train()

            df_v = pd.DataFrame({"subj": val_eval_cache["subjs"], "y": val_eval_cache["ys"], "p": probs_all})
            s_aucs: Dict[str, float] = {}
            s_baccs: Dict[str, float] = {}
            for sid, g in df_v.groupby("subj"):
                if g["y"].nunique() > 1:
                    s_aucs[str(sid)] = float(roc_auc_score(g["y"], g["p"]))
                    s_baccs[str(sid)] = float(balanced_accuracy_score(g["y"], (g["p"] >= 0.5).astype(int)))
            if s_aucs:
                val_subj_auc = float(np.mean(list(s_aucs.values())))
                val_subj_bacc = float(np.mean(list(s_baccs.values())))
                per_subj_str = " [" + " ".join(f"{k}:{v:.3f}" for k, v in sorted(s_aucs.items())) + "]"

                comp_score = 0.65 * val_subj_auc + 0.35 * val_subj_bacc
                last_pt = Path(trainer.save_dir) / "weights" / "last.pt"
                if use_model_soup and last_pt.exists():
                    ep_pt = Path(trainer.save_dir) / "weights" / f"_soup_ep_{ep_idx:02d}.pt"
                    shutil.copy2(last_pt, ep_pt)
                    epoch_ckpts.append((comp_score, val_subj_auc, ep_idx, ep_pt))

                if comp_score > best_subj_state["score"]:
                    best_subj_state["score"] = comp_score
                    best_subj_state["subj_auc"] = val_subj_auc
                    best_subj_state["epoch"] = ep_idx
                    best_subj_pt = Path(trainer.save_dir) / "weights" / "best_subject.pt"
                    best_subj_state["path"] = best_subj_pt
                    if last_pt.exists():
                        shutil.copy2(last_pt, best_subj_pt)

        subject_epoch_metrics[ep_idx] = {
            "val_subj_auc": val_subj_auc,
            "val_subj_bacc": val_subj_bacc,
        }

        star = " ★" if best_subj_state["epoch"] == ep_idx else ""
        log_line = (
            f"[Epoch {ep_idx:02d}/{total_ep:02d}] "
            f"tr_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc1:.4f} | val_subj_auc={val_subj_auc:.4f} | "
            f"val_subj_bacc={val_subj_bacc:.4f} | lr={cur_lr:.6f} | "
            f"time={ep_dur:.1f}s | elapsed={format_duration(elapsed)}{per_subj_str}{star}"
        )
        print(log_line)
        live_logs.append(log_line)

    yolo_model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

    try:
        train_results = yolo_model.train(
            data=str(train_data_dir),
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            optimizer=optimizer,
            lr0=learning_rate,
            lrf=0.05,
            weight_decay=weight_decay,
            dropout=dropout,
            warmup_epochs=warmup_epochs,
            freeze=freeze,
            cos_lr=True,
            auto_augment=None,
            fliplr=0.0,
            flipud=0.0,
            erasing=erasing,
            patience=patience,
            workers=0 if platform.system() == "Windows" else 4,
            device=target_device,
            seed=seed,
            project=str(PROJECT_ROOT / "runs_yolo"),
            name="member2_yolo11n_cls",
            exist_ok=True,
        )
    finally:
        if bal_work_dir is not None and bal_work_dir.exists():
            shutil.rmtree(bal_work_dir, ignore_errors=True)

    train_end_wall = datetime.now()
    total_train_time_sec = time.perf_counter() - train_t0

    run_dir = Path(train_results.save_dir)
    best_subj_pt = Path(best_subj_state["path"])
    best_pt_path = run_dir / "weights" / "best.pt"
    soup_used_epochs: Optional[List[int]] = None
    soup_val_subj_auc: Optional[float] = None
    soup_val_subj_bacc: Optional[float] = None

    # Top-K Model Soup (trung bình trọng số top-K epoch tốt nhất theo Val Subject-wise)
    selected_pt = best_subj_pt if best_subj_pt.exists() else best_pt_path
    if use_model_soup and len(epoch_ckpts) >= 2 and val_eval_cache["imgs"] is not None:
        ranked_ckpts = sorted(epoch_ckpts, key=lambda x: x[0], reverse=True)[: max(2, int(soup_top_k))]
        soup_pt = run_dir / "weights" / "best_soup.pt"
        eval_dev = torch.device(f"cuda:{target_device}" if str(target_device).isdigit() and torch.cuda.is_available() else "cpu")
        _build_model_soup_checkpoint(
            [p for _, _, _, p in ranked_ckpts],
            soup_pt,
            bn_data_dir=Path(data_dir),
            img_size=img_size,
            device=eval_dev,
        )
        m_soup = YOLO(str(soup_pt))
        m_soup.model.to(eval_dev).eval()
        v_arr = val_eval_cache["imgs"]
        probs_soup: List[float] = []
        with torch.no_grad():
            for start in range(0, len(v_arr), 128):
                chunk = v_arr[start : start + 128]
                t_ch = torch.from_numpy(chunk).to(eval_dev, non_blocking=True).float().div_(255.0)
                t_ch = t_ch.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
                out = m_soup.model(t_ch)
                pr = out[0] if isinstance(out, (tuple, list)) else out.softmax(1)
                probs_soup.extend(pr[:, 1].detach().cpu().numpy().tolist())
        df_vs = pd.DataFrame({"subj": val_eval_cache["subjs"], "y": val_eval_cache["ys"], "p": probs_soup})
        s_aucs_s = [float(roc_auc_score(g["y"], g["p"])) for _, g in df_vs.groupby("subj") if g["y"].nunique() > 1]
        s_baccs_s = [float(balanced_accuracy_score(g["y"], (g["p"] >= 0.5).astype(int))) for _, g in df_vs.groupby("subj") if g["y"].nunique() > 1]
        if s_aucs_s:
            soup_val_subj_auc = round(float(np.mean(s_aucs_s)), 5)
            soup_val_subj_bacc = round(float(np.mean(s_baccs_s)), 5)
            ep_list = [e for _, _, e, _ in ranked_ckpts]
            if soup_val_subj_auc >= best_subj_state["subj_auc"] - 0.005:
                selected_pt = soup_pt
                soup_used_epochs = ep_list
                soup_msg = (
                    f"[MODEL SOUP] Chọn Top-{len(ep_list)} Soup (epochs={ep_list}) | "
                    f"Val Subj-AUC={soup_val_subj_auc:.5f} (vs Single-Best={best_subj_state['subj_auc']:.5f}), "
                    f"Val Subj-BAcc@0.5={soup_val_subj_bacc:.5f}"
                )
            else:
                soup_msg = (
                    f"[MODEL SOUP] Giữ Single-Best Epoch {best_subj_state['epoch']} "
                    f"(Val Subj-AUC={best_subj_state['subj_auc']:.5f} > Top-{len(ep_list)} Soup={soup_val_subj_auc:.5f})"
                )
            print(soup_msg)
            live_logs.append(soup_msg)

    # Dọn các file checkpoint tạm _soup_ep_*.pt để không chiếm dung lượng đĩa
    for _, _, _, tmp_ep_pt in epoch_ckpts:
        try:
            tmp_ep_pt.unlink(missing_ok=True)
        except OSError:
            pass

    if selected_pt.exists():
        try:
            from ultralytics.utils.torch_utils import strip_optimizer

            strip_optimizer(selected_pt)
        except Exception:
            pass
        if selected_pt.resolve() != best_pt_path.resolve():
            shutil.copy2(selected_pt, best_pt_path)
    elif not best_pt_path.exists():
        best_pt_path = run_dir / "weights" / "last.pt"

    results_csv = run_dir / "results.csv"
    train_log_df, history, csv_meta = parse_yolo_results_csv(
        results_csv,
        subject_epoch_metrics=subject_epoch_metrics,
        best_epoch_override=best_subj_state["epoch"],
    )

    epochs_completed = csv_meta["epochs_completed"] or epochs
    avg_epoch_time_sec = (
        csv_meta["avg_epoch_time_sec"]
        if csv_meta["avg_epoch_time_sec"] > 0
        else (total_train_time_sec / max(epochs_completed, 1))
    )

    footer_lines = [
        "-" * 92,
        f"[DONE] HOÀN TẤT HUẤN LUYỆN ({epochs_completed}/{epochs} epochs)",
        f"  Thời gian kết thúc    : {train_end_wall.strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Tổng thời gian train  : {format_duration(total_train_time_sec)} ({total_train_time_sec:.2f} giây)",
        f"  Trung bình / epoch    : {format_duration(avg_epoch_time_sec)} ({avg_epoch_time_sec:.2f} giây)",
        (
            f"  Best Epoch (Subject)  : Epoch {csv_meta['best_epoch']} "
            f"(Val Subj-AUC={csv_meta['best_val_subj_auc']}, Val Subj-BAcc={csv_meta['best_val_subj_bacc']}, "
            f"Val Acc={csv_meta['best_val_acc']}, Val Loss={csv_meta['best_val_loss']})"
        ),
        "-" * 92,
    ]
    for line in footer_lines:
        print(line)
        live_logs.append(line)

    # Đánh giá trên tập Test đồng bộ (tuyệt đối không chạm tập Test trong quá trình train/chọn epoch)
    eval_out = _evaluate_yolo_on_test(
        best_pt_path=best_pt_path,
        data_dir=Path(data_dir),
        img_size=img_size,
        use_tta=use_tta,
        tune_threshold=tune_threshold,
        threshold=threshold,
    )
    test_samples = eval_out["test_samples"]
    y_true = eval_out["y_true"]
    y_pred = eval_out["y_pred"]
    y_prob = eval_out["y_prob"]
    latencies_ms = eval_out["latencies_ms"]
    eval_time_sec = eval_out["eval_time_sec"]
    total_params = eval_out["total_params"]
    best_threshold = eval_out["threshold_used"]
    val_tuned_score = eval_out["val_tuned_score"]

    th_msg = (
        f"[THRESHOLD] Ngưỡng quyết định: {best_threshold:.3f} "
        f"(tune_threshold={tune_threshold}, val_subj_bacc={val_tuned_score}) | TTA={use_tta}"
    )
    print(th_msg)
    live_logs.append(th_msg)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt_path, output_path)
    # Nhúng ngưỡng decision_threshold trực tiếp vào checkpoint .pt để Wrapper không phụ thuộc file report JSON ngoài
    try:
        ckpt_meta = torch.load(output_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt_meta, dict):
            ckpt_meta["decision_threshold"] = float(best_threshold)
            torch.save(ckpt_meta, output_path)
    except Exception:
        pass
    model_size_mb = output_path.stat().st_size / (1024 * 1024)

    per_subj_info = compute_per_subject_metrics(
        samples=test_samples,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
    )
    per_subject_df = per_subj_info["per_subject_df"]

    detailed = compute_detailed_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        latencies_ms=latencies_ms,
        model_size_mb=model_size_mb,
        total_params=total_params,
        train_time_sec=total_train_time_sec,
        subject_mean_auc=per_subj_info["subject_mean_auc"],
        subject_mean_bacc=per_subj_info["subject_mean_bacc"],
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
        "dropout": float(dropout),
        "weight_decay": float(weight_decay),
        "label_smoothing": float(label_smoothing),
        "patience": int(patience),
        "seed": int(seed),
        "threshold_used": float(best_threshold),
        "use_tta": bool(use_tta),
        "epochs_configured": int(epochs),
        "epochs_completed": int(epochs_completed),
        "best_epoch": csv_meta["best_epoch"],
        "best_val_acc": csv_meta["best_val_acc"],
        "best_val_loss": csv_meta["best_val_loss"],
        "best_val_subj_auc": csv_meta["best_val_subj_auc"],
        "best_val_subj_bacc": csv_meta["best_val_subj_bacc"],
        "train_start_time": train_start_wall.strftime("%Y-%m-%d %H:%M:%S"),
        "train_end_time": train_end_wall.strftime("%Y-%m-%d %H:%M:%S"),
        "train_time_sec": round(total_train_time_sec, 2),
        "train_time_formatted": format_duration(total_train_time_sec),
        "avg_epoch_time_sec": round(avg_epoch_time_sec, 2),
        "avg_epoch_time_formatted": format_duration(avg_epoch_time_sec),
        "eval_time_sec": eval_time_sec,
    }
    train_summary_df = _build_training_summary_df(training_timing)

    train_log_csv_path = out_log_dir / "member2_yolo11n_train_log.csv"
    if not train_log_df.empty:
        train_log_df.to_csv(train_log_csv_path, index=False, encoding="utf-8-sig")

    train_log_txt_path = out_log_dir / "member2_yolo11n_train_log.txt"
    live_logs.append("\n=== CLASSIFICATION REPORT (TEST SET) ===")
    live_logs.append(cls_report_text)
    if not per_subject_df.empty:
        live_logs.append("\n=== PER-SUBJECT EVALUATION (TEST SET) ===")
        live_logs.append(per_subject_df.to_string(index=False))
        live_logs.append(
            f"Subject-wise Mean Acc={per_subj_info['subject_mean_acc']} | "
            f"Balanced Acc={per_subj_info['subject_mean_bacc']} | "
            f"ROC-AUC={per_subj_info['subject_mean_auc']}"
        )
    with open(train_log_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(live_logs) + "\n")

    extra_metrics = {
        "preprocessing_mode": "YuNet_RollAlign_EyeMouthGray_ZScore_4Grid",
        "subject_balanced_train": bool(balanced_info.get("enabled", False)),
        "clean_train_noise": bool(balanced_info.get("clean_train_noise", False)),
        "alert_ear_quantile": float(alert_ear_quantile),
        "drowsy_ear_quantile": float(drowsy_ear_quantile),
        "max_yawn_share": float(max_yawn_share),
        "yawning_train_images": balanced_info.get("yawning_train_images"),
        "use_model_soup": bool(use_model_soup),
        "soup_used_epochs": soup_used_epochs,
        "soup_val_subj_auc": soup_val_subj_auc,
        "per_subj_per_cls": int(per_subj_per_cls) if balanced_info.get("enabled") else None,
        "use_multi_roi_aug": bool(use_multi_roi_aug),
        "use_tta": bool(use_tta),
        "best_val_threshold": best_threshold,
        "val_tuned_subj_bacc": val_tuned_score,
        "dropout": float(dropout),
        "weight_decay": float(weight_decay),
        "label_smoothing": float(label_smoothing),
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
        "best_val_subj_auc": csv_meta["best_val_subj_auc"],
        "best_val_subj_bacc": csv_meta["best_val_subj_bacc"],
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
        "test_subject_mean_acc": per_subj_info["subject_mean_acc"],
        "test_subject_mean_bacc": per_subj_info["subject_mean_bacc"],
        "test_subject_mean_auc": per_subj_info["subject_mean_auc"],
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
        "per_subject_df": per_subject_df,
        "latencies_ms": latencies_ms,
        "test_samples": test_samples,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "best_threshold": best_threshold,
        "use_tta": use_tta,
        "classification_report": cls_report_text,
        "report": report,
    }


def evaluate_existing_yolo_run(
    run_dir: Path = PROJECT_ROOT / "runs_yolo" / "member2_yolo11n_cls",
    weights_path: Optional[Path] = None,
    data_dir: Path = IMAGES_RGB_DIR,
    output_path: Path = MEMBER2_MODEL_PATH,
    img_size: int = YOLO_IMG_SIZE,
    use_tta: bool = True,
    tune_threshold: bool = True,
    threshold: float = 0.50,
    log_dir: Optional[Path] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Nạp lại một lần huấn luyện YOLO đã có sẵn để xuất đầy đủ log train, bảng thước đo,
    bảng theo từng Subject và dữ liệu vẽ biểu đồ mà không cần train lại từ đầu.
    """
    run_dir = Path(run_dir)
    out_log_dir = Path(log_dir) if log_dir is not None else REPORT_DIR
    out_log_dir.mkdir(parents=True, exist_ok=True)

    if weights_path is not None:
        best_pt_path = Path(weights_path)
    elif (run_dir / "weights" / "best.pt").exists():
        best_pt_path = run_dir / "weights" / "best.pt"
    elif (run_dir / "weights" / "best_soup.pt").exists():
        best_pt_path = run_dir / "weights" / "best_soup.pt"
    elif (run_dir / "weights" / "best_subject.pt").exists():
        best_pt_path = run_dir / "weights" / "best_subject.pt"
    elif Path(output_path).exists():
        best_pt_path = Path(output_path)
    else:
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số YOLO tại {run_dir / 'weights' / 'best.pt'} hoặc {output_path}"
        )

    # Ưu tiên đọc train_log CSV đã lưu (có sẵn cột val_subj_auc, is_best) nếu tồn tại
    saved_log_csv = out_log_dir / "member2_yolo11n_train_log.csv"
    results_csv = run_dir / "results.csv"
    if saved_log_csv.exists():
        saved_df = pd.read_csv(saved_log_csv)
        subj_map = {}
        best_ep_ov = None
        if "epoch" in saved_df.columns and "val_subj_auc" in saved_df.columns:
            for _, r in saved_df.iterrows():
                subj_map[int(r["epoch"])] = {
                    "val_subj_auc": float(r["val_subj_auc"]),
                    "val_subj_bacc": float(r.get("val_subj_bacc", np.nan)),
                }
            if "is_best" in saved_df.columns and saved_df["is_best"].any():
                best_ep_ov = int(saved_df.loc[saved_df["is_best"] == True, "epoch"].iloc[0])
        train_log_df, history, csv_meta = parse_yolo_results_csv(
            results_csv,
            subject_epoch_metrics=subj_map or None,
            best_epoch_override=best_ep_ov,
        )
    else:
        train_log_df, history, csv_meta = parse_yolo_results_csv(results_csv)

    total_train_time_sec = csv_meta["csv_total_time_sec"]
    avg_epoch_time_sec = csv_meta["avg_epoch_time_sec"]

    eval_out = _evaluate_yolo_on_test(
        best_pt_path=best_pt_path,
        data_dir=Path(data_dir),
        img_size=img_size,
        use_tta=use_tta,
        tune_threshold=tune_threshold,
        threshold=threshold,
    )
    test_samples = eval_out["test_samples"]
    y_true = eval_out["y_true"]
    y_pred = eval_out["y_pred"]
    y_prob = eval_out["y_prob"]
    latencies_ms = eval_out["latencies_ms"]
    best_threshold = eval_out["threshold_used"]
    model_size_mb = best_pt_path.stat().st_size / (1024 * 1024)

    per_subj_info = compute_per_subject_metrics(
        samples=test_samples,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
    )
    per_subject_df = per_subj_info["per_subject_df"]

    detailed = compute_detailed_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        latencies_ms=latencies_ms,
        model_size_mb=model_size_mb,
        total_params=eval_out["total_params"],
        train_time_sec=total_train_time_sec if total_train_time_sec > 0 else None,
        subject_mean_auc=per_subj_info["subject_mean_auc"],
        subject_mean_bacc=per_subj_info["subject_mean_bacc"],
    )

    cls_report_text = classification_report(
        y_true,
        y_pred,
        target_names=[CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[1]],
        digits=4,
        zero_division=0,
    )

    device_name = _get_device_display_name(0 if torch.cuda.is_available() else "cpu")
    training_timing: Dict[str, Any] = {
        "pretrained_weights": best_pt_path.name,
        "device": "0" if torch.cuda.is_available() else "cpu",
        "device_name": device_name,
        "img_size": int(img_size),
        "batch_size": "N/A (loaded)",
        "learning_rate": "N/A (loaded)",
        "dropout": "N/A (loaded)",
        "weight_decay": "N/A (loaded)",
        "label_smoothing": "N/A (loaded)",
        "threshold_used": float(best_threshold),
        "use_tta": bool(use_tta),
        "epochs_configured": csv_meta["epochs_completed"],
        "epochs_completed": csv_meta["epochs_completed"],
        "best_epoch": csv_meta["best_epoch"],
        "best_val_acc": csv_meta["best_val_acc"],
        "best_val_loss": csv_meta["best_val_loss"],
        "best_val_subj_auc": csv_meta["best_val_subj_auc"],
        "best_val_subj_bacc": csv_meta["best_val_subj_bacc"],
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
                "preprocessing_mode": "YuNet_RollAlign_EyeMouthGray_ZScore_4Grid",
                "use_tta": bool(use_tta),
                "best_val_threshold": best_threshold,
                "val_tuned_subj_bacc": eval_out["val_tuned_score"],
                "device_name": device_name,
                "img_size": int(img_size),
                "model_size_mb": round(model_size_mb, 3),
                "total_params": eval_out["total_params"],
                "epochs_completed": csv_meta["epochs_completed"],
                "best_epoch": csv_meta["best_epoch"],
                "best_val_acc": csv_meta["best_val_acc"],
                "best_val_loss": csv_meta["best_val_loss"],
                "best_val_subj_auc": csv_meta["best_val_subj_auc"],
                "best_val_subj_bacc": csv_meta["best_val_subj_bacc"],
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
                "test_subject_mean_acc": per_subj_info["subject_mean_acc"],
                "test_subject_mean_bacc": per_subj_info["subject_mean_bacc"],
                "test_subject_mean_auc": per_subj_info["subject_mean_auc"],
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
        "train_log_csv_path": saved_log_csv if saved_log_csv.exists() else None,
        "train_log_txt_path": out_log_dir / "member2_yolo11n_train_log.txt",
        "training_timing": training_timing,
        "train_summary_df": train_summary_df,
        "detailed_metrics": detailed,
        "metrics_summary_df": detailed["metrics_summary_df"],
        "per_class_df": detailed["per_class_df"],
        "per_subject_df": per_subject_df,
        "latencies_ms": latencies_ms,
        "test_samples": test_samples,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "best_threshold": best_threshold,
        "use_tta": use_tta,
        "classification_report": cls_report_text,
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện Model 2 — YOLO11n-cls (Anti-Shortcut Eye-Mouth Grayscale 4-Grid 224x224)"
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--ls", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--per-subj", type=int, default=180)
    parser.add_argument("--weights", type=str, default="yolo11n-cls.pt")
    args = parser.parse_args()

    res = train_yolo_model(
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        dropout=args.dropout,
        weight_decay=args.wd,
        label_smoothing=args.ls,
        patience=args.patience,
        per_subj_per_cls=args.per_subj,
        pretrained_weights=args.weights,
    )
    print("\n--- TÓM TẮT THỜI GIAN HUẤN LUYỆN ---")
    print(res["train_summary_df"].to_string(index=False))
    print("\n--- BẢNG THƯỚC ĐO ĐÁNH GIÁ CHÍNH ---")
    print(res["metrics_summary_df"].to_string(index=False))
    print("\n--- ĐÁNH GIÁ THEO TỪNG SUBJECT (TEST SET) ---")
    print(res["per_subject_df"].to_string(index=False))
    print("\n--- CLASSIFICATION REPORT ---")
    print(res["classification_report"])


if __name__ == "__main__":
    main()
