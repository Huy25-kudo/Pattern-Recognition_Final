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
from typing import Any, Dict, List, Optional

import cv2
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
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
        records.append({"image_path": str(img_path.resolve()), "label": label})

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ trong {root}.")
    return df.sort_values("image_path").reset_index(drop=True)


def create_splits(
    raw_root: str | Path,
    max_samples_per_class: Optional[int] = None,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Tạo split xấp xỉ 70/15/15, giữ mọi ảnh cùng driver trong một split.

    DDD dùng tiền tố chữ trong filename làm mã driver (case-insensitive; chữ hoa
    và chữ thường biểu diễn lớp), theo đó A0001/a0001 thuộc cùng một nhóm.
    """
    set_seed(seed)
    raw_df = discover_dataset_images(raw_root)

    def driver_id(image_path: str) -> str:
        stem = Path(image_path).stem
        match = re.match(r"^([A-Za-z]+)\d+$", stem)
        if match is None:
            raise ValueError(
                f"Tên file DDD không đúng định dạng <driver-prefix><frame-id>: {stem!r}. "
                "Không thể tạo split chống rò rỉ theo driver."
            )
        return match.group(1).casefold()

    raw_df["driver_id"] = raw_df["image_path"].map(driver_id)

    if max_samples_per_class is not None:
        raw_df = (
            raw_df.groupby("label", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), max_samples_per_class), random_state=seed))
            .reset_index(drop=True)
        )

    n_groups = raw_df["driver_id"].nunique()
    n_folds = min(7, n_groups)
    if n_folds < 3:
        raise ValueError(f"Group split cần ít nhất 3 driver, chỉ tìm thấy {n_groups}.")

    fold_indices = list(
        StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
            raw_df, raw_df["label"], groups=raw_df["driver_id"]
        )
    )
    total_samples = len(raw_df)
    target_class_ratio = raw_df["label"].mean()
    best_pair = None
    best_cost = float("inf")
    for fold_a, fold_b in combinations(range(n_folds), 2):
        sizes = []
        class_cost = 0.0
        for fold_id in (fold_a, fold_b):
            indices = fold_indices[fold_id][1]
            fold_df = raw_df.iloc[indices]
            sizes.append(len(fold_df) / total_samples)
            class_cost += abs(float(fold_df["label"].mean()) - target_class_ratio)
        size_cost = sum((size - SPLIT_RATIOS["val"]) ** 2 for size in sizes)
        cost = size_cost + 0.25 * class_cost
        if cost < best_cost:
            best_cost, best_pair = cost, (fold_a, fold_b)

    assert best_pair is not None
    val_fold, test_fold = best_pair
    fold_to_split = {val_fold: "val", test_fold: "test"}
    frame_splits: Dict[int, str] = {}
    for fold_id, (_, indices) in enumerate(fold_indices):
        split_name = fold_to_split.get(fold_id, "train")
        for row_index in indices:
            frame_splits[int(row_index)] = split_name
    raw_df["split"] = [frame_splits[i] for i in range(len(raw_df))]
    splits_df = raw_df.drop(columns="driver_id")
    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(SPLITS_CSV, index=False, encoding="utf-8")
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
                        "yolo_crop_vis": yolo_prep.visualize_crop(frame_bgr, yolo_out["bbox"]),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị đồng bộ 3 bộ dữ liệu từ Driver Drowsiness Dataset.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Đường dẫn thư mục ảnh gốc (bỏ trống để tải Kagglehub).")
    parser.add_argument("--max-samples-per-class", type=int, default=None, help="Giới hạn số mẫu/lớp để test nhanh.")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else download_ddd_dataset()
    splits_df = create_splits(raw_dir, max_samples_per_class=args.max_samples_per_class)
    result = build_synced_datasets(splits_df)
    print(f"Hoàn tất! Tổng mẫu hợp lệ: {len(result['tabular_df']):,}")


if __name__ == "__main__":
    main()
