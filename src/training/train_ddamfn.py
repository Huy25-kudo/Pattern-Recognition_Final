"""
================================================================================
[HƯỚNG DẪN THÀNH VIÊN PHỤ TRÁCH MODEL 3 — DDAMFN (KHÓ NHẤT — RẤT NÊN DÙNG GPU/COLAB)]
================================================================================
1. Điều kiện trước khi chạy:
   - Đã có thư mục `data/images_aligned/{train,val,test}/{0_alert,1_drowsy}/`
     (từ Bước 0: `01_prepare_data.ipynb`).
2. Những chỗ thành viên ĐƯỢC PHÉP tùy chỉnh để tối ưu F1-Score:
   - Tham số huấn luyện: `epochs` (20–35), `batch_size` (64), `learning_rate` (1e-3 → 3e-4),
     `weight_decay`, `num_head` (2 hoặc 4), `dropout` (0.2–0.4), `att_loss_weight` (0.05–0.2).
   - Nếu tìm được trọng số pretrained DDAMFN, truyền đường dẫn vào `pretrained_path`.
   - Lưu ý Windows: giữ `num_workers=0`; trên Linux/Google Colab có thể tăng lên `2` hoặc `4`.
3. Những chỗ KHÔNG ĐƯỢC ĐỔI (để Backend & Frontend nạp nóng tự động):
   - Cấu trúc checkpoint dict lưu tại `saved_models/member3_ddamfn.pt`
     (`model_state_dict`, `num_classes`, `num_head`, `dropout`).
   - Đường dẫn file xuất ra:
       + Trọng số: `saved_models/member3_ddamfn.pt`
       + Báo cáo : `reports/member3_ddamfn_report.json`
4. Cách chạy:
   - Cách A (khuyên dùng — có ảnh minh họa & biểu đồ): mở `notebooks/04_train_member3_ddamfn.ipynb` và Run All.
   - Cách B (chạy nhanh qua terminal từ thư mục gốc):
       python -m src.training.train_ddamfn --epochs 20 --batch 64 --lr 0.001 --num-head 2
5. Sản phẩm cần nộp lại cho nhóm trưởng:
   - `saved_models/member3_ddamfn.pt` và `reports/member3_ddamfn_report.json`.
================================================================================
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

from sklearn.metrics import classification_report, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_FOLDER_NAMES,
    IMAGES_ALIGNED_DIR,
    MEMBER3_MODEL_PATH,
    RANDOM_SEED,
    REPORT_DIR,
    SPLITS_CSV,
)
from src.data_loader import get_ddamfn_transforms
from src.models.ddamfn_arch import AttentionLoss, DDAMFN
from src.utils import _safe_print, save_report, set_seed

DDAMFN_HISTORY_PATH = REPORT_DIR / "ddamfn" / "member3_ddamfn_history.json"


class DDAMFNImageDataset(Dataset):
    """DDAMFN-only aligned-face dataset, independent of the other models' split folders."""

    def __init__(self, samples: List[Tuple[Path, int]], is_train: bool) -> None:
        self.samples = samples
        self.transform = get_ddamfn_transforms(is_train=is_train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image_path, label = self.samples[idx]
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


def create_ddamfn_group_datasets(
    data_dir: Path = IMAGES_ALIGNED_DIR,
    splits_csv: Path = SPLITS_CSV,
    seed: int = RANDOM_SEED,
) -> Tuple[DDAMFNImageDataset, DDAMFNImageDataset, DDAMFNImageDataset]:
    """Create deterministic driver-disjoint train/val/test sets for DDAMFN only.

    The prepared image folders may have been generated with a random shared split.
    Image filenames encode the source-row index, so this function reassigns aligned
    images without changing the shared folders or any other model's data.
    """
    import pandas as pd
    from PIL import Image

    split_table = pd.read_csv(splits_csv)
    # Recreate the original group split order: discover_dataset_images sorts paths
    # before StratifiedGroupKFold. Keep the source row index for aligned filenames.
    split_table["_source_index"] = np.arange(len(split_table))
    split_table = split_table.sort_values("image_path").reset_index(drop=True)
    image_by_name: Dict[str, Tuple[Path, int]] = {}
    for folder_split in ("train", "val", "test"):
        for label, class_folder in CLASS_FOLDER_NAMES.items():
            class_dir = Path(data_dir) / folder_split / class_folder
            if class_dir.exists():
                for path in class_dir.iterdir():
                    if path.is_file():
                        image_by_name[path.name] = (path, int(label))

    groups: List[str] = []
    labels = split_table["label"].astype(int).tolist()
    for _, row in split_table.iterrows():
        basename = Path(str(row["image_path"])).stem
        match = re.match(r"^([A-Za-z]+)\d+$", basename)
        if match is None:
            raise ValueError(f"Cannot derive DDD driver group from filename: {basename!r}")
        groups.append(match.group(1).casefold())

    n_groups = len(set(groups))
    n_folds = min(7, n_groups)
    if n_folds < 3:
        raise ValueError(f"DDAMFN group split requires at least 3 drivers; got {n_groups}")
    folds = list(
        StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
            range(len(split_table)), labels, groups
        )
    )
    total = len(split_table)
    overall_positive_rate = float(np.mean(labels))
    best_pair: Optional[Tuple[int, int]] = None
    best_cost = float("inf")
    for val_fold, test_fold in combinations(range(n_folds), 2):
        cost = 0.0
        for fold_id in (val_fold, test_fold):
            indices = folds[fold_id][1]
            fold_rate = float(np.mean([labels[i] for i in indices]))
            cost += (len(indices) / total - 0.15) ** 2
            cost += 0.25 * abs(fold_rate - overall_positive_rate)
        if cost < best_cost:
            best_cost, best_pair = cost, (val_fold, test_fold)
    assert best_pair is not None

    assigned = ["train"] * len(split_table)
    for fold_id, split_name in ((best_pair[0], "val"), (best_pair[1], "test")):
        for sample_index in folds[fold_id][1]:
            assigned[int(sample_index)] = split_name

    grouped: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    split_groups: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for row_index, row in split_table.iterrows():
        source_index = int(row["_source_index"])
        filename = f"{source_index:06d}.jpg"
        item = image_by_name.get(filename)
        if item is None:
            continue  # preprocessing may have dropped unreadable/no-face images
        image_path, image_label = item
        label = int(row["label"])
        if image_label != label:
            raise ValueError(f"DDAMFN aligned label mismatch for {filename}")
        split_name = assigned[row_index]
        grouped[split_name].append((image_path, label))
        split_groups[split_name].add(groups[row_index])
    if (split_groups["train"] & split_groups["val"] or
            split_groups["train"] & split_groups["test"] or
            split_groups["val"] & split_groups["test"]):
        raise RuntimeError("Internal DDAMFN split error: driver overlap detected")

    return (
        DDAMFNImageDataset(grouped["train"], is_train=True),
        DDAMFNImageDataset(grouped["val"], is_train=False),
        DDAMFNImageDataset(grouped["test"], is_train=False),
    )


def evaluate_ddamfn_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion_ce: nn.Module,
    device: torch.device,
    decision_threshold: float = 0.5,
) -> Tuple[float, float, float, List[int], List[int], List[float]]:
    """Đánh giá 1 epoch trên tập Val hoặc Test."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_true: List[int] = []
    all_pred: List[int] = []
    all_prob: List[float] = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion_ce(logits, labels)

            probs = F.softmax(logits, dim=1)[:, 1]
            preds = (probs >= decision_threshold).long()

            total_loss += loss.item() * images.size(0)
            correct += (preds == labels).sum().item()
            total += images.size(0)

            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())
            all_prob.extend(probs.cpu().tolist())

    avg_loss = total_loss / max(total, 1)
    avg_acc = correct / max(total, 1)
    val_f1 = float(f1_score(all_true, all_pred, zero_division=0))
    return avg_loss, avg_acc, val_f1, all_true, all_pred, all_prob


def select_ddamfn_threshold(
    y_true: List[int],
    y_prob: List[float],
) -> Tuple[float, float]:
    """Choose the decision threshold on validation data by balanced accuracy."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    candidates = np.linspace(0.01, 0.99, 197)
    scored = [
        (balanced_accuracy_score(y_true_arr, y_prob_arr >= threshold), float(threshold))
        for threshold in candidates
    ]
    best_score = max(score for score, _ in scored)
    # Deterministic tie-break: choose the threshold closest to the conventional 0.5.
    best_threshold = min(
        (threshold for score, threshold in scored if np.isclose(score, best_score)),
        key=lambda threshold: abs(threshold - 0.5),
    )
    return best_threshold, float(best_score)


def train_ddamfn_model(
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    weight_decay: float = 5e-4,
    num_head: int = 2,
    dropout: float = 0.35,
    att_loss_weight: float = 0.05,
    label_smoothing: float = 0.05,
    pretrained_path: Optional[str] = None,
    num_workers: int = 0,
    data_dir: Path = IMAGES_ALIGNED_DIR,
    output_path: Path = MEMBER3_MODEL_PATH,
    device: Optional[str] = None,
    seed: int = RANDOM_SEED,
    patience: int = 3,
) -> Dict[str, Any]:
    """
    Huấn luyện DDAMFN trên tập ảnh căn chỉnh 112x112, tự động lưu checkpoint tốt nhất theo Val F1,
    đánh giá tập Test, đo single-frame latency và xuất báo cáo JSON vào `reports/`.
    """
    set_seed(seed)
    # Bound CPU-side tensor threads to avoid excess memory use on Windows.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    train_dataset, val_dataset, test_dataset = create_ddamfn_group_datasets(
        data_dir=Path(data_dir), splits_csv=SPLITS_CSV, seed=seed
    )

    # A singleton final batch collapses BatchNorm's 1x1 spatial features to one value/channel.
    # Drop only that pathological remainder; keep all other incomplete batches.
    drop_singleton_batch = len(train_dataset) % batch_size == 1
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=drop_singleton_batch,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = DDAMFN(
        num_classes=2,
        num_head=num_head,
        dropout=dropout,
        pretrained_path=pretrained_path,
    ).to(torch_device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion_ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    criterion_att = AttentionLoss(margin=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": [],
    }
    best_val_f1 = -1.0
    epochs_without_improvement = 0
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0

        pbar = tqdm(train_loader, desc=f"DDAMFN Epoch {epoch:02d}/{epochs:02d}", leave=False)
        for images, labels in pbar:
            images, labels = images.to(torch_device), labels.to(torch_device)
            optimizer.zero_grad()

            logits, head_vectors = model(images, return_attention=True)
            loss = criterion_ce(logits, labels) + att_loss_weight * criterion_att(head_vectors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            preds = logits.argmax(dim=1)
            tr_loss += loss.item() * images.size(0)
            tr_correct += (preds == labels).sum().item()
            tr_total += images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        ep_tr_loss = tr_loss / max(tr_total, 1)
        ep_tr_acc = tr_correct / max(tr_total, 1)
        ep_val_loss, ep_val_acc, ep_val_f1, _, _, _ = evaluate_ddamfn_epoch(
            model, val_loader, criterion_ce, torch_device
        )

        history["train_loss"].append(ep_tr_loss)
        history["val_loss"].append(ep_val_loss)
        history["train_acc"].append(ep_tr_acc)
        history["val_acc"].append(ep_val_acc)
        history["val_f1"].append(ep_val_f1)

        saved_flag = ""
        if ep_val_f1 > best_val_f1:
            best_val_f1 = ep_val_f1
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": 2,
                    "num_head": num_head,
                    "dropout": dropout,
                    "best_val_f1": best_val_f1,
                    "epoch": epoch,
                },
                output_path,
            )
            saved_flag = " <-- Best!"
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {ep_tr_loss:.4f}, Acc: {ep_tr_acc:.4f} | "
            f"Val Loss: {ep_val_loss:.4f}, Acc: {ep_val_acc:.4f}, F1: {ep_val_f1:.4f}{saved_flag}"
        )
        if patience > 0 and epochs_without_improvement >= patience:
            print(f"Early stopping: Val F1 không cải thiện sau {patience} epoch.")
            break

    DDAMFN_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DDAMFN_HISTORY_PATH.write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Nạp checkpoint tốt nhất để đánh giá trên tập Test
    ckpt = torch.load(output_path, map_location=torch_device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Calibrate only on validation data; never inspect the test labels when selecting this threshold.
    _, _, _, y_val, _, p_val = evaluate_ddamfn_epoch(
        model, val_loader, criterion_ce, torch_device, decision_threshold=0.5
    )
    decision_threshold, val_balanced_accuracy = select_ddamfn_threshold(y_val, p_val)
    ckpt["decision_threshold"] = decision_threshold
    ckpt["val_balanced_accuracy_at_threshold"] = val_balanced_accuracy
    ckpt["evaluation_split"] = "DDAMFN-only driver-group holdout"
    torch.save(ckpt, output_path)

    test_loss, test_acc, test_f1, y_true, y_pred, y_prob = evaluate_ddamfn_epoch(
        model, test_loader, criterion_ce, torch_device, decision_threshold=decision_threshold
    )

    # Đo single-frame latency (batch_size=1)
    n_bench = min(200, len(test_dataset))
    bench_tensors = [test_dataset[i][0].unsqueeze(0).to(torch_device) for i in range(n_bench)]
    with torch.no_grad():
        for _ in range(5):
            _ = model(bench_tensors[0])
        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for x in bench_tensors:
            _ = model(x)
        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        avg_latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(n_bench, 1)

    model_size_mb = output_path.stat().st_size / (1024 * 1024)
    cls_report_text = classification_report(
        y_true,
        y_pred,
        target_names=[CLASS_DISPLAY_NAMES[0], CLASS_DISPLAY_NAMES[1]],
        digits=4,
    )
    report = save_report(
        model_name="Member3_DDAMFN",
        y_true=y_true,
        y_pred=y_pred,
        latency_ms=avg_latency_ms,
        y_prob=y_prob,
        extra_metrics={
            "model_size_mb": round(model_size_mb, 3),
            "num_params": int(num_params),
            "device": str(torch_device),
            "best_epoch": int(ckpt.get("epoch", 0)),
            "best_val_f1": round(float(ckpt.get("best_val_f1", best_val_f1)), 4),
            "decision_threshold": round(float(decision_threshold), 4),
            "val_balanced_accuracy_at_threshold": round(val_balanced_accuracy, 4),
            "evaluation_split": "DDAMFN-only driver-group holdout",
            "split_samples": {
                "train": len(train_dataset),
                "val": len(val_dataset),
                "test": len(test_dataset),
            },
        },
    )

    return {
        "model": model,
        "model_path": output_path,
        "history": history,
        "test_dataset": test_dataset,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "classification_report": cls_report_text,
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Model 3 — DDAMFN (Aligned Face 112x112)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-head", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--att-loss-weight", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()

    res = train_ddamfn_model(
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        num_head=args.num_head,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        att_loss_weight=args.att_loss_weight,
        label_smoothing=args.label_smoothing,
        patience=args.patience,
    )
    _safe_print(res["classification_report"])


if __name__ == "__main__":
    main()
