"""
================================================================================
[HƯỚNG DẪN THÀNH VIÊN PHỤ TRÁCH MODEL 3 — DDAMFN (RẤT NÊN DÙNG GPU/COLAB)]
================================================================================
1. Điều kiện trước khi chạy:
   - Đã có thư mục `data/images_aligned/{train,val,test}/{0_alert,1_drowsy}/`
     (từ Bước 0: `01_prepare_data.ipynb`) và `data/splits.csv`.
   - Trọng số khởi tạo `saved_models/pretrained/ddamfn_affectnet8.pth` (checkpoint DDAMFN++
     chính thức huấn luyện nhận diện biểu cảm trên AffectNet-8). Nếu thiếu file, mô hình
     sẽ huấn luyện từ đầu — kết quả trên tài xế mới kém hơn rất nhiều.
2. Phương pháp:
   - Chia tập theo tài xế (driver-disjoint): tài xế ở tập Test không xuất hiện khi huấn luyện.
     Tập DDD chỉ có ~28 tài xế, mỗi tài xế là các frame gần trùng nhau của vài video, nên
     một CNN học từ đầu sẽ "học thuộc" danh tính/nền (train acc ~99%, test ~ngẫu nhiên).
   - Khởi tạo từ trọng số biểu cảm khuôn mặt và ĐÓNG BĂNG backbone MixedFeatureNet; chỉ huấn luyện
     2 Dual-Direction Attention head, GDConv và tầng phân loại. Thực nghiệm trên tập Val cho thấy
     mở backbone (kể cả lr rất nhỏ / chỉ 2 khối cuối) làm mạng học thuộc danh tính và Val AUC giảm
     (0.969 → ~0.94; mở toàn bộ với lr 1e-4: → ~0.65).
   - Mỗi epoch lấy mẫu cân bằng theo (tài xế, nhãn) để tài xế có nhiều frame không lấn át.
   - Chọn checkpoint theo Val ROC-AUC (không phụ thuộc ngưỡng), sau đó chọn ngưỡng quyết định
     trên tập Val theo balanced accuracy. Tập Test chỉ dùng một lần để báo cáo.
3. Những chỗ ĐƯỢC PHÉP tùy chỉnh: `epochs`, `batch_size`, `learning_rate`, `head_lr_mult`,
   `weight_decay`, `num_head`, `dropout`, `att_loss_weight`, `samples_per_epoch`,
   `backbone_lr_mult` / `unfreeze_last_n` / `freeze_epochs` (mở backbone), `pretrained_path`. Windows: notebook giữ `num_workers=0`.
4. KHÔNG ĐỔI (Backend & Frontend nạp tự động):
   - Checkpoint dict tại `saved_models/member3_ddamfn.pt`
     (`model_state_dict`, `num_classes`, `num_head`, `dropout`, `decision_threshold`).
   - Báo cáo: `reports/member3_ddamfn_report.json`.
5. Cách chạy:
   - Notebook: `notebooks/04_train_ddamfn.ipynb`.
   - Terminal (từ thư mục gốc dự án):
       python -m src.training.train_ddamfn --epochs 8 --batch 64 --workers 2
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_FOLDER_NAMES,
    DDAMFN_PRETRAINED_PATH,
    IMAGES_ALIGNED_DIR,
    MEMBER3_MODEL_PATH,
    RANDOM_SEED,
    REPORT_DIR,
    SPLITS_CSV,
)
from src.data_loader import get_ddamfn_transforms
from src.models.ddamfn_arch import AttentionLoss, DDAMFN, DDAMFNInferenceRunner
from src.utils import _safe_print, save_report, set_seed

DDAMFN_HISTORY_PATH = REPORT_DIR / "ddamfn" / "member3_ddamfn_history.json"
EVALUATION_SPLIT_NAME = "DDAMFN-only driver-group holdout"


class DDAMFNImageDataset(Dataset):
    """Tập ảnh khuôn mặt căn chỉnh của DDAMFN, kèm mã tài xế của từng ảnh."""

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        is_train: bool,
        groups: Optional[List[str]] = None,
    ) -> None:
        self.samples = samples
        self.groups = groups if groups is not None else [""] * len(samples)
        self.transform = get_ddamfn_transforms(is_train=is_train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image_path, label = self.samples[idx]
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


def driver_group_from_path(image_path: str) -> str:
    """Mã tài xế trong DDD: phần chữ của tên file (vd: `ZB0946.png` → `zb`)."""
    stem = Path(str(image_path).replace("\\", "/")).stem
    match = re.match(r"^([A-Za-z]+)\d+$", stem)
    if match is None:
        raise ValueError(f"Cannot derive DDD driver group from filename: {stem!r}")
    # Chữ hoa (Drowsy) và chữ thường (Non Drowsy) được gộp chung một nhóm để đảm bảo
    # không có rò rỉ nếu cùng một người; cách gộp này chỉ làm việc chia tập chặt hơn.
    return match.group(1).casefold()


def create_ddamfn_group_datasets(
    data_dir: Path = IMAGES_ALIGNED_DIR,
    splits_csv: Path = SPLITS_CSV,
    seed: int = RANDOM_SEED,
) -> Tuple[DDAMFNImageDataset, DDAMFNImageDataset, DDAMFNImageDataset]:
    """Tạo tập train/val/test không trùng tài xế, xác định (deterministic), chỉ cho DDAMFN.

    Thư mục ảnh dùng chung được chia ngẫu nhiên theo frame (rò rỉ tài xế). Tên file ảnh căn chỉnh
    mã hóa chỉ số dòng gốc trong `splits.csv`, nên hàm này gán lại ảnh vào các tập theo tài xế
    mà không thay đổi thư mục dùng chung hay dữ liệu của các mô hình khác.
    """
    import pandas as pd

    split_table = pd.read_csv(splits_csv)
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

    labels = split_table["label"].astype(int).tolist()
    groups = [driver_group_from_path(p) for p in split_table["image_path"]]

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
    grouped_ids: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for row_index, row in split_table.iterrows():
        filename = f"{int(row['_source_index']):06d}.jpg"
        item = image_by_name.get(filename)
        if item is None:
            continue  # preprocessing may have dropped unreadable/no-face images
        image_path, image_label = item
        label = int(row["label"])
        if image_label != label:
            raise ValueError(f"DDAMFN aligned label mismatch for {filename}")
        split_name = assigned[row_index]
        grouped[split_name].append((image_path, label))
        grouped_ids[split_name].append(groups[row_index])

    split_groups = {name: set(ids) for name, ids in grouped_ids.items()}
    if (split_groups["train"] & split_groups["val"] or
            split_groups["train"] & split_groups["test"] or
            split_groups["val"] & split_groups["test"]):
        raise RuntimeError("Internal DDAMFN split error: driver overlap detected")

    return (
        DDAMFNImageDataset(grouped["train"], is_train=True, groups=grouped_ids["train"]),
        DDAMFNImageDataset(grouped["val"], is_train=False, groups=grouped_ids["val"]),
        DDAMFNImageDataset(grouped["test"], is_train=False, groups=grouped_ids["test"]),
    )


def make_driver_balanced_sampler(
    dataset: DDAMFNImageDataset,
    num_samples: int,
    seed: int = RANDOM_SEED,
) -> WeightedRandomSampler:
    """Mỗi cặp (tài xế, nhãn) có tổng xác suất được lấy mẫu bằng nhau trong một epoch."""
    keys = [(g, int(lbl)) for g, (_, lbl) in zip(dataset.groups, dataset.samples)]
    counts = Counter(keys)
    weights = torch.tensor([1.0 / counts[k] for k in keys], dtype=torch.double)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=num_samples, replacement=True, generator=generator)


def evaluate_ddamfn_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion_ce: nn.Module,
    device: torch.device,
    decision_threshold: float = 0.5,
) -> Tuple[float, float, float, List[int], List[int], List[float]]:
    """Đánh giá 1 epoch trên tập Val hoặc Test.

    Trả về (loss, accuracy, F1, y_true, y_pred, y_prob) với y_pred = (P(buồn ngủ) >= ngưỡng).
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_true: List[int] = []
    all_pred: List[int] = []
    all_prob: List[float] = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images).float()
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
    f1 = float(f1_score(all_true, all_pred, zero_division=0))
    return avg_loss, avg_acc, f1, all_true, all_pred, all_prob


def safe_roc_auc(y_true: List[int], y_prob: List[float]) -> float:
    return float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else float("nan")


def select_ddamfn_threshold(
    y_true: List[int],
    y_prob: List[float],
) -> Tuple[float, float]:
    """Chọn ngưỡng quyết định trên tập Val theo balanced accuracy (không nhìn nhãn tập Test)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    candidates = np.linspace(0.01, 0.99, 197)
    scored = [
        (balanced_accuracy_score(y_true_arr, y_prob_arr >= threshold), float(threshold))
        for threshold in candidates
    ]
    best_score = max(score for score, _ in scored)
    # Tie-break xác định: chọn ngưỡng gần 0.5 nhất.
    best_threshold = min(
        (threshold for score, threshold in scored if np.isclose(score, best_score)),
        key=lambda threshold: abs(threshold - 0.5),
    )
    return best_threshold, float(best_score)


def _backbone_trainable_indices(model: DDAMFN, unfreeze_last_n: Optional[int]) -> List[int]:
    n_blocks = len(model.features)
    if unfreeze_last_n is None or unfreeze_last_n >= n_blocks:
        return list(range(n_blocks))
    return list(range(n_blocks - max(0, int(unfreeze_last_n)), n_blocks))


def _configure_backbone(model: DDAMFN, trainable_indices: List[int]) -> None:
    """Bật/tắt gradient từng khối backbone; khối đóng băng giữ BatchNorm ở chế độ eval."""
    trainable = set(trainable_indices)
    for idx, block in enumerate(model.features):
        is_trainable = idx in trainable
        for p in block.parameters():
            p.requires_grad_(is_trainable)
        if not is_trainable:
            block.eval()


def train_ddamfn_model(
    epochs: int = 8,
    batch_size: int = 64,
    learning_rate: float = 1e-4,
    head_lr_mult: float = 10.0,
    backbone_lr_mult: float = 0.0,
    unfreeze_last_n: Optional[int] = 2,
    weight_decay: float = 0.05,
    num_head: int = 2,
    dropout: float = 0.3,
    att_loss_weight: float = 0.1,
    label_smoothing: float = 0.1,
    pretrained_path: Optional[str] = "default",
    samples_per_epoch: int = 8192,
    freeze_epochs: int = 1,
    warmup_epochs: float = 0.5,
    num_workers: int = 0,
    use_amp: bool = True,
    data_dir: Path = IMAGES_ALIGNED_DIR,
    output_path: Path = MEMBER3_MODEL_PATH,
    device: Optional[str] = None,
    seed: int = RANDOM_SEED,
    patience: int = 3,
    report_dir: Optional[Path] = None,
    run_test: bool = True,
) -> Dict[str, Any]:
    """
    Fine-tune DDAMFN trên ảnh căn chỉnh 112x112, lưu checkpoint tốt nhất theo Val ROC-AUC,
    chọn ngưỡng trên Val, đánh giá Test, đo latency và xuất báo cáo JSON vào `reports/`.

    `pretrained_path="default"` dùng `DDAMFN_PRETRAINED_PATH` nếu file tồn tại; `None` để học từ đầu.
    Backbone MixedFeatureNet đóng băng trong `freeze_epochs` epoch đầu; sau đó `unfreeze_last_n` khối cuối
    được mở với learning rate `learning_rate * backbone_lr_mult` (`backbone_lr_mult=0` = đóng băng hoàn toàn;
    `unfreeze_last_n=None` = mở toàn bộ). Trên DDD, mở backbone với lr lớn khiến mạng học thuộc danh tính tài xế.
    `run_test=False` dừng sau khi chọn ngưỡng trên Val (dùng khi so sánh cấu hình, không chạm tập Test).
    """
    set_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_enabled = bool(use_amp and torch_device.type == "cuda")

    if pretrained_path == "default":
        pretrained_path = str(DDAMFN_PRETRAINED_PATH) if DDAMFN_PRETRAINED_PATH.exists() else None
        if pretrained_path is None:
            print(f"[CẢNH BÁO] Không tìm thấy {DDAMFN_PRETRAINED_PATH}; huấn luyện DDAMFN từ đầu.")
    if pretrained_path is None:
        # Không có trọng số pretrained: bắt buộc huấn luyện toàn bộ mạng.
        freeze_epochs, backbone_lr_mult, unfreeze_last_n = 0, 1.0, None

    train_dataset, val_dataset, test_dataset = create_ddamfn_group_datasets(
        data_dir=Path(data_dir), splits_csv=SPLITS_CSV, seed=seed
    )
    samples_per_epoch = int(samples_per_epoch) if samples_per_epoch else len(train_dataset)
    loader_kwargs: Dict[str, Any] = dict(
        num_workers=num_workers,
        pin_memory=torch_device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=make_driver_balanced_sampler(train_dataset, samples_per_epoch, seed=seed),
        drop_last=True,  # tránh batch cuối 1 mẫu làm hỏng thống kê BatchNorm
        **loader_kwargs,
    )
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, **loader_kwargs)

    model = DDAMFN(
        num_classes=2,
        num_head=num_head,
        dropout=dropout,
        pretrained_path=pretrained_path,
    ).to(torch_device)
    num_params = sum(p.numel() for p in model.parameters())

    criterion_train = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    criterion_eval = nn.CrossEntropyLoss()
    criterion_att = AttentionLoss()

    classifier_params = model.head_parameters()
    backbone_params = list(model.features.parameters())
    taken = {id(p) for p in classifier_params} | {id(p) for p in backbone_params}
    attention_params = [p for p in model.parameters() if id(p) not in taken]  # DDA heads + GDConv
    param_groups = [
        {"params": attention_params, "lr": learning_rate},
        {"params": classifier_params, "lr": learning_rate * head_lr_mult},
    ]
    if backbone_lr_mult > 0:
        param_groups.append({"params": backbone_params, "lr": learning_rate * backbone_lr_mult})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    unfrozen_indices = (
        _backbone_trainable_indices(model, unfreeze_last_n) if backbone_lr_mult > 0 else []
    )
    steps_per_epoch = len(train_loader)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history: Dict[str, List[float]] = {
        "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": [], "val_auc": [],
    }
    best_val_auc = -1.0
    epochs_without_improvement = 0
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        backbone_frozen = epoch <= freeze_epochs or not unfrozen_indices
        model.train()
        _configure_backbone(model, [] if backbone_frozen else unfrozen_indices)
        tr_loss, tr_correct, tr_total = 0.0, 0, 0

        pbar = tqdm(train_loader, desc=f"DDAMFN Epoch {epoch:02d}/{epochs:02d}", leave=False)
        for images, labels in pbar:
            images = images.to(torch_device, non_blocking=True)
            labels = labels.to(torch_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch_device.type, dtype=torch.float16, enabled=amp_enabled):
                logits, heads = model(images, return_attention=True)
                loss = criterion_train(logits.float(), labels)
                if att_loss_weight > 0:
                    loss = loss + att_loss_weight * criterion_att(heads)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            tr_loss += loss.item() * images.size(0)
            tr_correct += (logits.argmax(dim=1) == labels).sum().item()
            tr_total += images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        ep_tr_loss = tr_loss / max(tr_total, 1)
        ep_tr_acc = tr_correct / max(tr_total, 1)
        ep_val_loss, ep_val_acc, ep_val_f1, y_val, _, p_val = evaluate_ddamfn_epoch(
            model, val_loader, criterion_eval, torch_device
        )
        ep_val_auc = safe_roc_auc(y_val, p_val)

        history["train_loss"].append(ep_tr_loss)
        history["val_loss"].append(ep_val_loss)
        history["train_acc"].append(ep_tr_acc)
        history["val_acc"].append(ep_val_acc)
        history["val_f1"].append(ep_val_f1)
        history["val_auc"].append(ep_val_auc)

        saved_flag = ""
        if ep_val_auc > best_val_auc:
            best_val_auc = ep_val_auc
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": 2,
                    "num_head": num_head,
                    "dropout": dropout,
                    "arch": "DDAMFN++ (MixedFeatureNet + DDA heads)",
                    "pretrained_from": Path(pretrained_path).name if pretrained_path else None,
                    "best_val_auc": best_val_auc,
                    "best_val_f1": ep_val_f1,
                    "epoch": epoch,
                },
                output_path,
            )
            saved_flag = " <-- Best!"
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d}{' [backbone frozen]' if backbone_frozen else ''} | "
            f"Train Loss: {ep_tr_loss:.4f}, Acc: {ep_tr_acc:.4f} | "
            f"Val Loss: {ep_val_loss:.4f}, Acc: {ep_val_acc:.4f}, F1: {ep_val_f1:.4f}, "
            f"AUC: {ep_val_auc:.4f}{saved_flag}",
            flush=True,
        )
        if patience > 0 and epochs_without_improvement >= patience:
            print(f"Early stopping: Val AUC không cải thiện sau {patience} epoch.")
            break

    history_path = (
        Path(report_dir) / "ddamfn" / DDAMFN_HISTORY_PATH.name if report_dir is not None else DDAMFN_HISTORY_PATH
    )
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

    # Nạp checkpoint tốt nhất
    ckpt = torch.load(output_path, map_location=torch_device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Chọn ngưỡng chỉ trên Val; không bao giờ nhìn nhãn Test khi chọn ngưỡng.
    _, _, _, y_val, _, p_val = evaluate_ddamfn_epoch(
        model, val_loader, criterion_eval, torch_device, decision_threshold=0.5
    )
    decision_threshold, val_balanced_accuracy = select_ddamfn_threshold(y_val, p_val)
    ckpt["decision_threshold"] = decision_threshold
    ckpt["val_balanced_accuracy_at_threshold"] = val_balanced_accuracy
    ckpt["evaluation_split"] = EVALUATION_SPLIT_NAME
    torch.save(ckpt, output_path)
    print(
        f"Best epoch {ckpt['epoch']}: Val AUC={ckpt['best_val_auc']:.4f} | "
        f"threshold={decision_threshold:.3f}, Val balanced acc={val_balanced_accuracy:.4f}",
        flush=True,
    )
    if not run_test:
        return {
            "model": model, "model_path": output_path, "history": history,
            "best_val_auc": float(ckpt["best_val_auc"]),
            "decision_threshold": decision_threshold,
            "val_balanced_accuracy": val_balanced_accuracy,
        }

    test_loss, test_acc, test_f1, y_true, y_pred, y_prob = evaluate_ddamfn_epoch(
        model, test_loader, criterion_eval, torch_device, decision_threshold=decision_threshold
    )

    # Đo single-frame latency (batch_size=1) bằng đúng bộ chạy suy luận mà Web App sử dụng.
    del train_loader  # giải phóng DataLoader worker để không tranh CPU khi đo latency
    runner = DDAMFNInferenceRunner(model, torch_device)
    n_bench = min(200, len(test_dataset))
    bench_tensors = [test_dataset[i][0].unsqueeze(0).to(torch_device) for i in range(n_bench)]
    for _ in range(10):
        _ = runner(bench_tensors[0])
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x in bench_tensors:
        _ = runner(x)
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
            "pretrained_from": Path(pretrained_path).name if pretrained_path else None,
            "best_epoch": int(ckpt.get("epoch", 0)),
            "best_val_auc": round(float(ckpt.get("best_val_auc", best_val_auc)), 4),
            "best_val_f1_at_0.5": round(float(ckpt.get("best_val_f1", 0.0)), 4),
            "decision_threshold": round(float(decision_threshold), 4),
            "val_balanced_accuracy_at_threshold": round(val_balanced_accuracy, 4),
            "test_balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
            "evaluation_split": EVALUATION_SPLIT_NAME,
            "split_samples": {
                "train": len(train_dataset),
                "val": len(val_dataset),
                "test": len(test_dataset),
            },
            "split_drivers": {
                "train": len(set(train_dataset.groups)),
                "val": len(set(val_dataset.groups)),
                "test": len(set(test_dataset.groups)),
            },
        },
        report_dir=report_dir,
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
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr-mult", type=float, default=10.0)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.0,
                        help="Hệ số lr cho backbone sau freeze-epochs; 0 = đóng băng backbone")
    parser.add_argument("--unfreeze-last-n", type=int, default=2,
                        help="Số khối cuối của backbone được mở (-1 = toàn bộ)")
    parser.add_argument("--num-head", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--att-loss-weight", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--samples-per-epoch", type=int, default=8192)
    parser.add_argument("--freeze-epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--pretrained", type=str, default="default",
        help="Đường dẫn trọng số khởi tạo; 'default' = saved_models/pretrained/ddamfn_affectnet8.pth; 'none' = học từ đầu",
    )
    parser.add_argument("--output", type=str, default=str(MEMBER3_MODEL_PATH))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    res = train_ddamfn_model(
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        head_lr_mult=args.head_lr_mult,
        backbone_lr_mult=args.backbone_lr_mult,
        unfreeze_last_n=None if args.unfreeze_last_n < 0 else args.unfreeze_last_n,
        num_head=args.num_head,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        att_loss_weight=args.att_loss_weight,
        label_smoothing=args.label_smoothing,
        samples_per_epoch=args.samples_per_epoch,
        freeze_epochs=args.freeze_epochs,
        patience=args.patience,
        num_workers=args.workers,
        pretrained_path=None if args.pretrained.lower() == "none" else args.pretrained,
        output_path=Path(args.output),
        seed=args.seed,
    )
    _safe_print(res["classification_report"])
    _safe_print(json.dumps({k: v for k, v in res["report"].items() if k != "confusion_matrix"},
                           indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
