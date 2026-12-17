"""
================================================================================
[HƯỚNG DẪN — BƯỚC 0: CHUẨN BỊ DỮ LIỆU ĐỒNG BỘ (CHỈ 1 THÀNH VIÊN CHẠY)]
================================================================================
Mục tiêu:
  1. Tải Driver Drowsiness Dataset (DDD) từ Kaggle bằng `kagglehub`.
  2. Chia theo driver ID cố định, xấp xỉ 70% train / 15% val / 15% test
     (lưu tại `data/splits.csv`), không để ảnh cùng một driver lọt qua nhiều tập.
  3. Chạy MediaPipe 1 lần và gọi 3 bộ tiền xử lý tách riêng:
     - `TabularPreprocessor` -> `data/tabular/features.csv` (cho XGBoost)
     - `YOLOPreprocessor`    -> `data/images_rgb/` 224x224  (cho YOLO11n-cls)
     - `DDAMFNPreprocessor`  -> `data/images_aligned/` 112x112 (cho DDAMFN)
     - Lưu thêm ảnh gốc đại diện vào `data/samples_raw/` để máy thành viên khác xem được ví dụ.

Cách chạy từng bước từ thư mục gốc `drowsiness_project/`:
  - Test nhanh toàn luồng (~2-3 phút):
      python -m src.training.prepare_dataset --max-samples-per-class 1500
  - Chạy toàn bộ dữ liệu chính thức:
      python -m src.training.prepare_dataset
  - Sau khi chạy xong: NÉN toàn bộ thư mục `data/` gửi cho 2 thành viên còn lại!
================================================================================
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from tqdm.auto import tqdm

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_FOLDER_NAMES,
    IMAGES_ALIGNED_DIR,
    IMAGES_RGB_DIR,
    RANDOM_SEED,
    SAMPLES_RAW_DIR,
    SPLIT_RATIOS,
    SPLITS_CSV,
    TABULAR_CSV,
)
from src.preprocessing import (
    DDAMFNPreprocessor,
    FaceLandmarkExtractor,
    TabularPreprocessor,
    YOLOPreprocessor,
)
from src.utils import set_seed

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KAGGLE_DATASET_SLUG = "ismailnasri20/driver-drowsiness-dataset-ddd"


def download_ddd_dataset(slug: str = KAGGLE_DATASET_SLUG) -> Path:
    """Tải Driver Drowsiness Dataset từ Kaggle bằng `kagglehub`."""
    import kagglehub

    dataset_path = Path(kagglehub.dataset_download(slug))
    return dataset_path


def extract_subject_id(image_path: str | Path) -> str:
    """
    Trích xuất mã định danh người/video (`subject_id`) từ tên file ảnh để chia tập theo Subject-Disjoint,
    tránh rò rỉ dữ liệu (data leakage) giữa các khung hình liên tiếp cùng 1 người.

    Ví dụ trên bộ Driver Drowsiness Dataset (DDD):
      - `Drowsy/A0350.png` và `Non Drowsy/a0704.png` -> cùng `subject_id = "a"`
      - `Drowsy/ZB0946.png` và `Non Drowsy/zb0012.png` -> cùng `subject_id = "zb"`
    """
    stem = Path(str(image_path)).stem.strip()
    # Chuẩn DDD: tiền tố chữ cái + số thứ tự frame (vd: A0350, zb0012)
    m = re.match(r"^([A-Za-z]+)\d+$", stem)
    if m:
        return m.group(1).lower()
    # Dự phòng cho bộ dữ liệu khác có dạng subject01_0005 hoặc person-3-12
    m2 = re.match(r"^(.+?)[_-]\d+$", stem)
    if m2:
        return m2.group(1).lower()
    return stem.lower()


def discover_dataset_images(root_path: str | Path) -> pd.DataFrame:
    """Quét đệ quy thư mục ảnh gốc để tìm 2 lớp: 0 (Non Drowsy/Alert) và 1 (Drowsy)."""
    root = Path(root_path)
    records: List[Dict[str, Any]] = []

    for img_path in root.rglob("*"):
        if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTS:
            continue
        parent_name = img_path.parent.name.strip().lower().replace("_", " ").replace("-", " ")
        if "non drowsy" in parent_name or "nondrowsy" in parent_name or "alert" in parent_name:
            label = 0
        elif "drowsy" in parent_name:
            label = 1
        else:
            continue
        resolved = str(img_path.resolve())
        records.append(
            {
                "image_path": resolved,
                "label": label,
                "subject_id": extract_subject_id(resolved),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ trong {root}.")
    return df.sort_values("image_path").reset_index(drop=True)


def _assign_subject_disjoint_splits(
    raw_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    n_trials: int = 10000,
) -> pd.DataFrame:
    """
    Chia tập 70/15/15 theo `subject_id` (Subject-Disjoint / Group-Stratified Split):
      - Đảm bảo 1 người CHỈ xuất hiện ở đúng 1 tập (`train` HOẶC `val` HOẶC `test`),
        loại bỏ hoàn toàn rò rỉ frame liên tiếp (frame leakage).
      - Giữ các subject chỉ có 1 lớp (nếu có, vd `f`, `t` trong DDD) trong tập `train`
        để tập `val` và `test` luôn có đủ cả 2 lớp từ từng subject.
      - Tối ưu tỷ lệ số mẫu (~70/15/15) và tỷ lệ nhãn Buồn ngủ cân bằng giữa 3 tập.
    """
    df = raw_df.copy()
    if "subject_id" not in df.columns:
        df["subject_id"] = df["image_path"].apply(extract_subject_id)

    subj_stats = (
        df.groupby("subject_id")["label"]
        .agg(
            total="count",
            n_pos=lambda s: int((s == 1).sum()),
            n_neg=lambda s: int((s == 0).sum()),
        )
        .reset_index()
        .sort_values("subject_id")
        .reset_index(drop=True)
    )

    single_cls = subj_stats[(subj_stats["n_pos"] == 0) | (subj_stats["n_neg"] == 0)][
        "subject_id"
    ].tolist()
    dual_cls = (
        subj_stats[(subj_stats["n_pos"] > 0) & (subj_stats["n_neg"] > 0)]
        .copy()
        .reset_index(drop=True)
    )

    # Nếu bộ dữ liệu quá nhỏ (< 3 subject đủ 2 lớp), fallback sang stratified split
    if len(dual_cls) < 3:
        val_test_ratio = SPLIT_RATIOS["val"] + SPLIT_RATIOS["test"]
        test_share = SPLIT_RATIOS["test"] / val_test_ratio
        train_df, temp_df = train_test_split(
            df, test_size=val_test_ratio, stratify=df["label"], random_state=seed
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=test_share, stratify=temp_df["label"], random_state=seed
        )
        return pd.concat(
            [
                train_df.assign(split="train"),
                val_df.assign(split="val"),
                test_df.assign(split="test"),
            ],
            ignore_index=True,
        )

    total_n = len(df)
    global_pos = float(df["label"].mean())
    n_dual = len(dual_cls)
    n_val_target = max(1, round(len(subj_stats) * SPLIT_RATIOS["val"]))
    n_test_target = max(1, round(len(subj_stats) * SPLIT_RATIOS["test"]))

    totals = dual_cls["total"].to_numpy()
    pos_counts = dual_cls["n_pos"].to_numpy()
    subjs = dual_cls["subject_id"].to_numpy()

    single_mask = subj_stats["subject_id"].isin(single_cls)
    single_total = int(subj_stats.loc[single_mask, "total"].sum())
    single_pos = int(subj_stats.loc[single_mask, "n_pos"].sum())

    rng = np.random.default_rng(seed)
    best_score = float("inf")
    best_assign: Optional[Tuple[List[str], List[str], List[str]]] = None

    val_lo = max(1, n_val_target - 1)
    val_hi = max(val_lo + 1, min(n_dual - 1, n_val_target + 2))

    for _ in range(n_trials):
        perm = rng.permutation(n_dual)
        nv = int(rng.integers(val_lo, val_hi))
        test_lo = max(1, n_test_target - 1)
        test_hi = max(test_lo + 1, min(n_dual - nv, n_test_target + 2))
        if test_lo >= n_dual - nv:
            continue
        nt = int(rng.integers(test_lo, test_hi))
        if nv + nt >= n_dual:
            continue

        val_idx = perm[:nv]
        test_idx = perm[nv : nv + nt]
        train_idx = perm[nv + nt :]

        tr_n = int(totals[train_idx].sum()) + single_total
        va_n = int(totals[val_idx].sum())
        te_n = int(totals[test_idx].sum())

        tr_p = (int(pos_counts[train_idx].sum()) + single_pos) / max(tr_n, 1)
        va_p = int(pos_counts[val_idx].sum()) / max(va_n, 1)
        te_p = int(pos_counts[test_idx].sum()) / max(te_n, 1)

        ratio_err = (
            abs(tr_n / total_n - SPLIT_RATIOS["train"])
            + abs(va_n / total_n - SPLIT_RATIOS["val"])
            + abs(te_n / total_n - SPLIT_RATIOS["test"])
        )
        pos_err = (
            abs(tr_p - global_pos)
            + abs(va_p - global_pos)
            + abs(te_p - global_pos)
        )
        score = ratio_err * 2.0 + pos_err * 2.0
        if score < best_score:
            best_score = score
            best_assign = (
                sorted(list(subjs[train_idx]) + single_cls),
                sorted(list(subjs[val_idx])),
                sorted(list(subjs[test_idx])),
            )

    assert best_assign is not None
    train_subjs, val_subjs, test_subjs = best_assign
    subj_to_split: Dict[str, str] = {}
    for s in train_subjs:
        subj_to_split[s] = "train"
    for s in val_subjs:
        subj_to_split[s] = "val"
    for s in test_subjs:
        subj_to_split[s] = "test"

    df["split"] = df["subject_id"].map(subj_to_split)

    # Kiểm tra cứng: không có subject nào xuất hiện ở >1 tập
    assert set(train_subjs).isdisjoint(val_subjs)
    assert set(train_subjs).isdisjoint(test_subjs)
    assert set(val_subjs).isdisjoint(test_subjs)

    return df.reset_index(drop=True)


def create_splits(
    raw_root: str | Path,
    max_samples_per_class: Optional[int] = None,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Tạo và lưu bảng chia tập cố định `data/splits.csv` (xấp xỉ 70/15/15 theo Subject-Disjoint /
    Driver ID) nhằm ngăn hoàn toàn data leakage giữa các khung hình video liên tiếp của cùng 1 người.

    Trên bộ DDD, tiền tố chữ trong tên file là mã driver (không phân biệt hoa/thường:
    vd `Drowsy/A0001.png` và `Non Drowsy/a0001.png` thuộc cùng `subject_id = "a"`).
    """
    set_seed(seed)
    raw_df = discover_dataset_images(raw_root)
    splits_df = _assign_subject_disjoint_splits(raw_df, seed=seed)

    if max_samples_per_class is not None:
        # Lấy mẫu đều theo từng (split, label) sau khi đã tách subject để KHÔNG gây rò rỉ
        sampled_parts: List[pd.DataFrame] = []
        for sp, ratio in SPLIT_RATIOS.items():
            target_per_cls = max(1, int(round(max_samples_per_class * ratio)))
            for lbl in (0, 1):
                sub = splits_df[(splits_df["split"] == sp) & (splits_df["label"] == lbl)]
                if len(sub) > target_per_cls:
                    # Lấy mẫu đều theo stride trên danh sách ảnh đã sort (giảm trùng lặp frame liền kề)
                    idx = np.linspace(0, len(sub) - 1, target_per_cls, dtype=int)
                    sub = sub.iloc[idx]
                sampled_parts.append(sub)
        splits_df = pd.concat(sampled_parts, ignore_index=True)

    # Xáo trộn nhẹ thứ tự trong từng tập (giữ nguyên cột split & subject_id)
    splits_df = pd.concat(
        [
            splits_df[splits_df["split"] == sp].sample(frac=1.0, random_state=seed)
            for sp in ("train", "val", "test")
        ],
        ignore_index=True,
    )

    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(SPLITS_CSV, index=False, encoding="utf-8")

    print("=" * 72)
    print("[SUBJECT-DISJOINT SPLIT] Kết quả chia tập không rò rỉ dữ liệu:")
    for sp in ("train", "val", "test"):
        sub = splits_df[splits_df["split"] == sp]
        subjs = sorted(sub["subject_id"].unique().tolist())
        pos_pct = 100.0 * sub["label"].mean() if len(sub) else 0.0
        print(
            f"  {sp:5s}: {len(sub):6,d} ảnh ({100.0 * len(sub) / max(len(splits_df), 1):5.2f}%) | "
            f"Buồn ngủ: {pos_pct:5.2f}% | {len(subjs):2d} subjects: {subjs}"
        )
    print("=" * 72)
    return splits_df


def build_synced_datasets(
    splits_df: pd.DataFrame,
    min_detection_confidence: float = 0.5,
    max_preview_per_class: int = 2,
) -> Dict[str, Any]:
    """
    Chạy 3 bộ tiền xử lý tách riêng (TabularPreprocessor, YOLOPreprocessor, DDAMFNPreprocessor)
    và lưu đồng bộ 3 bộ dữ liệu đầu vào + các mẫu minh họa trước/sau xử lý.
    """
    for base_dir in (IMAGES_RGB_DIR, IMAGES_ALIGNED_DIR):
        for sp in ("train", "val", "test"):
            sp_dir = base_dir / sp
            if sp_dir.exists():
                shutil.rmtree(sp_dir)
            for folder_name in CLASS_FOLDER_NAMES.values():
                (sp_dir / folder_name).mkdir(parents=True, exist_ok=True)

    # Lưu sẵn vài ảnh gốc đại diện vào data/samples_raw/ để các thành viên khác
    # khi nhận thư mục data/ vẫn chạy được phần minh họa Ảnh gốc -> Ảnh sau xử lý
    if SAMPLES_RAW_DIR.exists():
        shutil.rmtree(SAMPLES_RAW_DIR)
    for folder_name in CLASS_FOLDER_NAMES.values():
        (SAMPLES_RAW_DIR / folder_name).mkdir(parents=True, exist_ok=True)

    tabular_prep = TabularPreprocessor()
    yolo_prep = YOLOPreprocessor()
    ddamfn_prep = DDAMFNPreprocessor()

    tabular_rows: List[Dict[str, Any]] = []
    preview_samples: List[Dict[str, Any]] = []
    dropped_unreadable = 0
    dropped_no_face = 0

    with FaceLandmarkExtractor(
        static_image_mode=True, min_detection_confidence=min_detection_confidence
    ) as extractor:
        for idx, row in tqdm(splits_df.iterrows(), total=len(splits_df), desc="Tiền xử lý 3 nhánh"):
            img_path = str(row["image_path"])
            label = int(row["label"])
            split = str(row["split"])
            subject_id = (
                str(row["subject_id"])
                if "subject_id" in splits_df.columns and pd.notna(row["subject_id"])
                else extract_subject_id(img_path)
            )
            class_folder = CLASS_FOLDER_NAMES[label]

            frame_bgr = cv2.imread(img_path)
            if frame_bgr is None:
                dropped_unreadable += 1
                continue

            pts = extractor.extract(frame_bgr)
            if pts is None:
                dropped_no_face += 1
                continue

            # 1. Tiền xử lý riêng cho Model 1 (XGBoost — Tabular)
            tab_out = tabular_prep.transform(frame_bgr, pts)
            # 2. Tiền xử lý riêng cho Model 2 (YOLO11n-cls — Crop RGB 224x224)
            yolo_out = yolo_prep.transform(frame_bgr, pts)
            # 3. Tiền xử lý riêng cho Model 3 (DDAMFN — Aligned Face 112x112)
            ddamfn_out = ddamfn_prep.transform(frame_bgr, pts)

            file_stem = f"{idx:06d}.jpg"
            tabular_rows.append(
                {
                    **tab_out["features_dict"],
                    "label": label,
                    "split": split,
                    "subject_id": subject_id,
                    "image_file": file_stem,
                }
            )

            cv2.imwrite(
                str(IMAGES_RGB_DIR / split / class_folder / file_stem),
                cv2.cvtColor(yolo_out["face_rgb"], cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            cv2.imwrite(
                str(IMAGES_ALIGNED_DIR / split / class_folder / file_stem),
                cv2.cvtColor(ddamfn_out["aligned_face"], cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )

            if sum(1 for s in preview_samples if s["label"] == label) < max_preview_per_class:
                cv2.imwrite(
                    str(SAMPLES_RAW_DIR / class_folder / file_stem),
                    frame_bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
                preview_samples.append(
                    {
                        "label": label,
                        "label_name": CLASS_DISPLAY_NAMES[label],
                        "orig_rgb": cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                        "tabular_vis": tabular_prep.visualize(frame_bgr, pts),
                        "features_dict": tab_out["features_dict"],
                        "yolo_crop_vis": yolo_prep.visualize_crop(
                            frame_bgr, yolo_out["bbox"], yolo_out.get("landmarks_5pts")
                        ),
                        "face_rgb": yolo_out["face_rgb"].copy(),
                        "ddamfn_5pts_vis": ddamfn_prep.visualize_5pts(
                            frame_bgr, ddamfn_out["landmarks_5pts"]
                        ),
                        "aligned_face": ddamfn_out["aligned_face"].copy(),
                    }
                )

    tabular_df = pd.DataFrame(tabular_rows)
    TABULAR_CSV.parent.mkdir(parents=True, exist_ok=True)
    tabular_df.to_csv(TABULAR_CSV, index=False, encoding="utf-8")

    return {
        "tabular_df": tabular_df,
        "preview_samples": preview_samples,
        "dropped_unreadable": dropped_unreadable,
        "dropped_no_face": dropped_no_face,
    }


def resplit_existing_datasets(seed: int = RANDOM_SEED) -> Dict[str, Any]:
    """
    Chia lại bộ dữ liệu ĐÃ tiền xử lý sẵn (`data/splits.csv`, `data/tabular/features.csv`,
    `data/images_rgb/`, `data/images_aligned/`) sang chuẩn Subject-Disjoint (không rò rỉ
    frame/người) mà KHÔNG cần chạy lại MediaPipe từ đầu.
    """
    if not SPLITS_CSV.exists() or not TABULAR_CSV.exists():
        raise FileNotFoundError(
            "Không tìm thấy `data/splits.csv` hoặc `data/tabular/features.csv`. "
            "Hãy chạy prepare_dataset đầy đủ trước."
        )

    set_seed(seed)
    old_splits = pd.read_csv(SPLITS_CSV)
    old_tab = pd.read_csv(TABULAR_CSV)

    # Bảo toàn chỉ số dòng gốc (tương ứng tên file 000000.jpg -> idx=0)
    old_splits = old_splits.reset_index(drop=True)
    old_splits["_orig_idx"] = old_splits.index
    old_splits["subject_id"] = old_splits["image_path"].apply(extract_subject_id)

    new_splits_all = _assign_subject_disjoint_splits(
        old_splits[["image_path", "label", "subject_id", "_orig_idx"]],
        seed=seed,
    )
    idx_to_new_split = dict(zip(new_splits_all["_orig_idx"], new_splits_all["split"]))
    idx_to_subject = dict(zip(new_splits_all["_orig_idx"], new_splits_all["subject_id"]))

    # Cập nhật lại bảng splits.csv (giữ nguyên thứ tự index gốc để map 1-1 với image_file)
    updated_splits = old_splits.copy()
    updated_splits["split"] = updated_splits["_orig_idx"].map(idx_to_new_split)
    updated_splits = updated_splits[["image_path", "label", "subject_id", "split"]]
    updated_splits.to_csv(SPLITS_CSV, index=False, encoding="utf-8")

    # Đảm bảo các thư mục đích tồn tại
    for base_dir in (IMAGES_RGB_DIR, IMAGES_ALIGNED_DIR):
        for sp in ("train", "val", "test"):
            for folder_name in CLASS_FOLDER_NAMES.values():
                (base_dir / sp / folder_name).mkdir(parents=True, exist_ok=True)
        # Xóa cache cũ của Ultralytics nếu có để YOLO không dùng danh sách ảnh cũ
        for cache_file in base_dir.rglob("*.cache"):
            try:
                cache_file.unlink()
            except OSError:
                pass

    # Di chuyển ảnh đã xử lý sang đúng thư mục split mới
    moved_rgb = 0
    moved_aligned = 0
    missing_rgb = 0
    missing_aligned = 0

    new_tab_splits: List[str] = []
    new_tab_subjects: List[str] = []

    for _, row in tqdm(old_tab.iterrows(), total=len(old_tab), desc="Chia lại Subject-Disjoint"):
        image_file = str(row["image_file"])
        orig_idx = int(Path(image_file).stem)
        old_sp = str(row["split"])
        new_sp = str(idx_to_new_split[orig_idx])
        subj = str(idx_to_subject[orig_idx])
        label = int(row["label"])
        class_folder = CLASS_FOLDER_NAMES[label]

        new_tab_splits.append(new_sp)
        new_tab_subjects.append(subj)

        if old_sp != new_sp:
            for base_dir, is_rgb in ((IMAGES_RGB_DIR, True), (IMAGES_ALIGNED_DIR, False)):
                src = base_dir / old_sp / class_folder / image_file
                dst = base_dir / new_sp / class_folder / image_file
                if src.exists():
                    shutil.move(str(src), str(dst))
                    if is_rgb:
                        moved_rgb += 1
                    else:
                        moved_aligned += 1
                elif not dst.exists():
                    if is_rgb:
                        missing_rgb += 1
                    else:
                        missing_aligned += 1

    updated_tab = old_tab.copy()
    updated_tab["split"] = new_tab_splits
    updated_tab["subject_id"] = new_tab_subjects
    # Giữ thứ tự cột gọn gàng
    ordered_cols = [c for c in updated_tab.columns if c not in ("label", "split", "subject_id", "image_file")]
    ordered_cols += ["label", "split", "subject_id", "image_file"]
    updated_tab = updated_tab[ordered_cols]
    updated_tab.to_csv(TABULAR_CSV, index=False, encoding="utf-8")

    # Kiểm tra cứng zero overlap
    split_subjects = {
        sp: set(updated_tab[updated_tab["split"] == sp]["subject_id"].unique())
        for sp in ("train", "val", "test")
    }
    assert split_subjects["train"].isdisjoint(split_subjects["val"])
    assert split_subjects["train"].isdisjoint(split_subjects["test"])
    assert split_subjects["val"].isdisjoint(split_subjects["test"])

    print("=" * 72)
    print("[RESPLIT COMPLETE] Đã chia lại dữ liệu sang Subject-Disjoint (0% rò rỉ):")
    for sp in ("train", "val", "test"):
        sub = updated_tab[updated_tab["split"] == sp]
        subjs = sorted(split_subjects[sp])
        pos_pct = 100.0 * sub["label"].mean() if len(sub) else 0.0
        print(
            f"  {sp:5s}: {len(sub):6,d} mẫu ({100.0 * len(sub) / max(len(updated_tab), 1):5.2f}%) | "
            f"Buồn ngủ: {pos_pct:5.2f}% | {len(subjs):2d} subjects: {subjs}"
        )
    print(f"  Đã di chuyển ảnh RGB: {moved_rgb:,} | Aligned: {moved_aligned:,}")
    if missing_rgb or missing_aligned:
        print(f"  [Cảnh báo] Thiếu file ảnh: RGB={missing_rgb}, Aligned={missing_aligned}")
    print("=" * 72)

    return {
        "splits_df": updated_splits,
        "tabular_df": updated_tab,
        "moved_rgb": moved_rgb,
        "moved_aligned": moved_aligned,
        "missing_rgb": missing_rgb,
        "missing_aligned": missing_aligned,
    }


def rebuild_yolo_dataset(
    num_workers: int = 4,
    jpeg_quality: int = 95,
) -> Dict[str, Any]:
    """
    Tái tạo riêng nhánh ảnh cho Model 2 (`data/images_rgb/`) bằng bộ tiền xử lý nâng cao
    `YOLOPreprocessor` (OpenCV YuNet + Roll Alignment + LAB-CLAHE + Multi-ROI 4-Grid 224x224)
    — KHÔNG dùng MediaPipe, KHÔNG ảnh hưởng dữ liệu Tabular/DDAMFN và giữ nguyên 100% tập chia
    Subject-Disjoint hiện tại trong `data/splits.csv` & `data/tabular/features.csv`.
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading

    if not SPLITS_CSV.exists() or not TABULAR_CSV.exists():
        raise FileNotFoundError(
            "Không tìm thấy `data/splits.csv` hoặc `data/tabular/features.csv`. "
            "Hãy chạy prepare_dataset đầy đủ trước."
        )

    splits_df = pd.read_csv(SPLITS_CSV).reset_index(drop=True)
    tab_df = pd.read_csv(TABULAR_CSV)

    # Làm sạch thư mục images_rgb và cache cũ của Ultralytics
    for sp in ("train", "val", "test"):
        sp_dir = IMAGES_RGB_DIR / sp
        if sp_dir.exists():
            shutil.rmtree(sp_dir)
        for folder_name in CLASS_FOLDER_NAMES.values():
            (sp_dir / folder_name).mkdir(parents=True, exist_ok=True)
    for cache_file in IMAGES_RGB_DIR.rglob("*.cache"):
        try:
            cache_file.unlink()
        except OSError:
            pass

    tasks: List[Tuple[str, str, str]] = []
    for _, row in tab_df.iterrows():
        image_file = str(row["image_file"])
        orig_idx = int(Path(image_file).stem)
        raw_path = str(splits_df.loc[orig_idx, "image_path"])
        split = str(row["split"])
        class_folder = CLASS_FOLDER_NAMES[int(row["label"])]
        dst_path = str(IMAGES_RGB_DIR / split / class_folder / image_file)
        tasks.append((raw_path, dst_path, split))

    thread_local = threading.local()

    def _get_prep() -> YOLOPreprocessor:
        prep = getattr(thread_local, "prep", None)
        if prep is None:
            prep = YOLOPreprocessor(
                use_yunet=True,
                use_multi_roi=True,
                use_eye_mouth_gray=True,
                use_illumination_norm=True,
                use_background_blur=True,
            )
            thread_local.prep = prep
        return prep

    def _process_one(item: Tuple[str, str, str]) -> str:
        raw_path, dst_path, _ = item
        bgr = cv2.imread(raw_path)
        if bgr is None:
            return "unreadable"
        prep = _get_prep()
        out = prep.transform_from_image(bgr)
        if out is not None:
            detector_used = "yunet"
        else:
            out = prep.transform(bgr, pts=None)
            detector_used = str(out.get("detector", "fallback"))

        cv2.imwrite(
            dst_path,
            cv2.cvtColor(out["face_rgb"], cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        )
        return detector_used

    counts = {"yunet": 0, "fallback": 0, "unreadable": 0}
    workers = max(1, int(num_workers))
    if workers == 1:
        for t in tqdm(tasks, desc="Tái tạo YOLO Multi-ROI (YuNet)"):
            status = _process_one(t)
            counts["yunet" if status == "yunet" else ("unreadable" if status == "unreadable" else "fallback")] += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for status in tqdm(
                ex.map(_process_one, tasks, chunksize=32),
                total=len(tasks),
                desc=f"Tái tạo YOLO Multi-ROI (YuNet x{workers})",
            ):
                counts["yunet" if status == "yunet" else ("unreadable" if status == "unreadable" else "fallback")] += 1

    total_ok = counts["yunet"] + counts["fallback"]
    print("=" * 72)
    print("[YOLO EYE-MOUTH GRAY REBUILD COMPLETE] Tiền xử lý YuNet + Roll + Eye-Mouth Grayscale 4-Grid:")
    print(f"  Tổng ảnh đã xuất  : {total_ok:,}/{len(tasks):,}")
    print(f"  YuNet phát hiện   : {counts['yunet']:,} ({100.0 * counts['yunet'] / max(total_ok, 1):.2f}%)")
    print(f"  Fallback full-img : {counts['fallback']:,}")
    if counts["unreadable"]:
        print(f"  Không đọc được    : {counts['unreadable']:,}")
    print("=" * 72)
    return {"total": len(tasks), **counts}


def rebuild_tabular_features(
    splits_df: Optional[pd.DataFrame] = None,
    min_detection_confidence: float = 0.5,
) -> pd.DataFrame:
    """
    Chỉ trích xuất lại `data/tabular/features.csv` từ `data/splits.csv` hiện có,
    giữ nguyên toàn bộ `splits.csv`, `images_rgb/` và `images_aligned/` (bảo toàn cột `subject_id`).
    """
    if splits_df is None:
        if not SPLITS_CSV.exists():
            raise FileNotFoundError(f"Không tìm thấy {SPLITS_CSV}. Hãy chạy prepare_dataset đầy đủ trước.")
        splits_df = pd.read_csv(SPLITS_CSV)

    tabular_prep = TabularPreprocessor()
    tabular_rows: List[Dict[str, Any]] = []

    with FaceLandmarkExtractor(
        static_image_mode=True, min_detection_confidence=min_detection_confidence
    ) as extractor:
        for idx, row in tqdm(splits_df.iterrows(), total=len(splits_df), desc="Tái tạo tabular features"):
            img_path = str(row["image_path"])
            label = int(row["label"])
            split = str(row["split"])
            subject_id = (
                str(row["subject_id"])
                if "subject_id" in splits_df.columns and pd.notna(row["subject_id"])
                else extract_subject_id(img_path)
            )

            frame_bgr = cv2.imread(img_path)
            if frame_bgr is None:
                continue

            pts = extractor.extract(frame_bgr)
            if pts is None:
                continue

            tab_out = tabular_prep.transform(frame_bgr, pts)
            tabular_rows.append(
                {
                    **tab_out["features_dict"],
                    "label": label,
                    "split": split,
                    "subject_id": subject_id,
                    "image_file": f"{idx:06d}.jpg",
                }
            )

    tabular_df = pd.DataFrame(tabular_rows)
    TABULAR_CSV.parent.mkdir(parents=True, exist_ok=True)
    tabular_df.to_csv(TABULAR_CSV, index=False, encoding="utf-8")
    return tabular_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị đồng bộ 3 bộ dữ liệu từ Driver Drowsiness Dataset.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Đường dẫn thư mục ảnh gốc (bỏ trống để tải Kagglehub).")
    parser.add_argument("--max-samples-per-class", type=int, default=None, help="Giới hạn số mẫu/lớp để test nhanh.")
    parser.add_argument(
        "--resplit-only",
        action="store_true",
        help="Chỉ chia lại bộ dữ liệu đã tiền xử lý sang Subject-Disjoint (không chạy lại MediaPipe).",
    )
    parser.add_argument(
        "--rebuild-yolo-only",
        action="store_true",
        help="Chỉ tái tạo lại nhánh data/images_rgb/ bằng YuNet + Eye-Mouth Grayscale 4-Grid (không chạy lại MediaPipe).",
    )
    parser.add_argument(
        "--tabular-only",
        action="store_true",
        help="Chỉ tạo lại data/tabular/features.csv từ data/splits.csv hiện có (không đụng thư mục ảnh).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Số luồng CPU cho --rebuild-yolo-only.")
    args = parser.parse_args()

    if args.resplit_only:
        resplit_existing_datasets()
        return

    if args.rebuild_yolo_only:
        rebuild_yolo_dataset(num_workers=args.workers)
        return

    if args.tabular_only:
        tabular_df = rebuild_tabular_features()
        print(f"Hoàn tất tái tạo tabular! Tổng mẫu hợp lệ: {len(tabular_df):,}")
        return

    raw_dir = Path(args.raw_dir) if args.raw_dir else download_ddd_dataset()
    splits_df = create_splits(raw_dir, max_samples_per_class=args.max_samples_per_class)
    result = build_synced_datasets(splits_df)
    print(f"Hoàn tất! Tổng mẫu hợp lệ: {len(result['tabular_df']):,}")


if __name__ == "__main__":
    main()
