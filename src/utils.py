"""
Các hàm tiện ích dùng chung cho đánh giá mô hình, lưu báo cáo JSON và vẽ biểu đồ.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import CLASS_DISPLAY_NAMES, RANDOM_SEED, REPORT_DIR


def _safe_print(message: str) -> None:
    """Print Unicode report text safely in Windows terminals with legacy encodings."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        message.encode(encoding)
    except UnicodeEncodeError:
        message = message.encode(encoding, errors="replace").decode(encoding, errors="replace")
    print(message)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Cố định random seed cho Python, NumPy và PyTorch để kết quả tái lập được."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _slugify(name: str) -> str:
    """Chuyển tên mô hình thành tên file an toàn."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower())
    return slug.strip("_") or "model"


def save_report(
    model_name: str,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    latency_ms: float,
    y_prob: Optional[Sequence[float]] = None,
    extra_metrics: Optional[Dict[str, Any]] = None,
    report_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Tính toán đầy đủ các chỉ số đánh giá trên tập Test và xuất ra file JSON chuẩn
    trong thư mục reports/ để Notebook 05_compare_results.ipynb tổng hợp tự động.

    Args:
        model_name: Tên định danh mô hình (vd: 'Member1_XGBoost', 'Member2_YOLO11n', 'Member3_DDAMFN').
        y_true: Nhãn thật (0 hoặc 1).
        y_pred: Nhãn dự đoán (0 hoặc 1).
        latency_ms: Thời gian suy luận trung bình cho 1 mẫu (ms).
        y_prob: Xác suất lớp 1 (Buồn ngủ), dùng để tính ROC-AUC nếu có.
        extra_metrics: Thông tin bổ sung (vd: số tham số, kích thước file model MB).
        report_dir: Thư mục lưu báo cáo (mặc định: reports/).

    Returns:
        Dictionary báo cáo đã được lưu.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist()

    roc_auc: Optional[float] = None
    if y_prob is not None and len(np.unique(y_true_arr)) > 1:
        try:
            roc_auc = float(roc_auc_score(y_true_arr, np.asarray(y_prob, dtype=float)))
        except ValueError:
            roc_auc = None

    latency_val = float(max(latency_ms, 1e-6))
    fps = float(1000.0 / latency_val)

    report: Dict[str, Any] = {
        "model_name": model_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "num_test_samples": int(len(y_true_arr)),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "latency_ms": round(latency_val, 3),
        "fps": round(fps, 2),
        "confusion_matrix": cm,
    }
    if extra_metrics:
        report["extra"] = extra_metrics

    out_dir = Path(report_dir) if report_dir is not None else REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{_slugify(model_name)}_report.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    _safe_print("=" * 60)
    _safe_print(f"BÁO CÁO ĐÁNH GIÁ MÔ HÌNH: {model_name}")
    _safe_print("=" * 60)
    _safe_print(f"  Accuracy   : {report['accuracy']:.4f}")
    _safe_print(f"  Precision  : {report['precision']:.4f}")
    _safe_print(f"  Recall     : {report['recall']:.4f}  (Quan trọng: khả năng bắt kịp lúc buồn ngủ)")
    _safe_print(f"  F1-Score   : {report['f1_score']:.4f}")
    if roc_auc is not None:
        _safe_print(f"  ROC-AUC    : {report['roc_auc']:.4f}")
    _safe_print(f"  Latency    : {report['latency_ms']:.3f} ms/mẫu (~{report['fps']:.1f} FPS)")
    _safe_print(f"  Đã lưu tại : {out_path}")
    _safe_print("=" * 60)
    return report


def load_all_reports(report_dir: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Đọc toàn bộ các file JSON kết quả trong reports/ thành bảng DataFrame."""
    target_dir = Path(report_dir) if report_dir is not None else REPORT_DIR
    rows: List[Dict[str, Any]] = []
    for json_file in sorted(target_dir.glob("*.json")):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["_file"] = json_file.name
            rows.append(data)
        except Exception as exc:
            print(f"[Cảnh báo] Không đọc được {json_file.name}: {exc}")

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    model_name: str,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Vẽ Confusion Matrix chuẩn cho bài toán phân loại 2 lớp Tỉnh táo / Buồn ngủ."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    labels = [CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[1]]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=11)
    ax.set_ylabel("Nhãn thực tế (Actual)", fontsize=11)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, weight="bold")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_learning_curves(
    history: Dict[str, Sequence[float]],
    model_name: str,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Vẽ biểu đồ Loss và Accuracy theo Epoch.
    history cần chứa các key: 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
    """
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss
    axes[0].plot(epochs, history.get("train_loss", []), marker="o", label="Train Loss")
    if "val_loss" in history:
        axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{model_name} — Loss theo Epoch", weight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, history.get("train_acc", []), marker="o", label="Train Acc")
    if "val_acc" in history:
        axes[1].plot(epochs, history["val_acc"], marker="s", label="Val Acc")
    axes[1].set_title(f"{model_name} — Accuracy theo Epoch", weight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_class_distribution(
    df: pd.DataFrame,
    split_col: str = "split",
    label_col: str = "label",
    title: str = "Phân bố lớp theo từng tập dữ liệu",
) -> None:
    """Vẽ biểu đồ cột so sánh số lượng mẫu Tỉnh táo (0) vs Buồn ngủ (1) giữa train/val/test."""
    plot_df = df.copy()
    plot_df["Trạng thái"] = plot_df[label_col].map(CLASS_DISPLAY_NAMES)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.countplot(
        data=plot_df,
        x=split_col,
        hue="Trạng thái",
        order=["train", "val", "test"],
        palette=["#10b981", "#ef4444"],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fontsize=9)
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_xlabel("Tập dữ liệu (Split)")
    ax.set_ylabel("Số lượng mẫu")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.show()
