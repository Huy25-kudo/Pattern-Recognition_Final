"""
Các hàm nạp dữ liệu chuẩn dùng chung cho cả 3 thành viên.

- Thành viên 1 (Tabular): load_tabular()
- Thành viên 2 (Ảnh RGB 224x224): get_image_paths()
- Thành viên 3 (Ảnh Aligned 112x112): get_image_paths(), AlignedFaceDataset, get_ddamfn_transforms()
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import (
    CLASS_FOLDER_NAMES,
    DDAMFN_IMG_SIZE,
    FEATURE_COLUMNS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGES_ALIGNED_DIR,
    IMAGES_RGB_DIR,
    SAMPLES_RAW_DIR,
    SPLITS_CSV,
    TABULAR_CSV,
)

VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_tabular(
    split: Optional[str] = None,
    csv_path: Optional[Union[str, Path]] = None,
) -> Union[
    Tuple[pd.DataFrame, pd.Series],
    Dict[str, Tuple[pd.DataFrame, pd.Series]],
]:
    """
    Nạp dữ liệu đặc trưng dạng bảng cho Thành viên 1 (XGBoost).

    Args:
        split: 'train', 'val', 'test' hoặc None (trả về dict cả 3 tập).
        csv_path: Đường dẫn file CSV (mặc định: data/tabular/features.csv).

    Returns:
        - Nếu truyền split: tuple (X, y) với X là DataFrame 7 cột đặc trưng, y là Series nhãn.
        - Nếu split=None: dict {'train': (X_tr, y_tr), 'val': (X_va, y_va), 'test': (X_te, y_te)}.
    """
    path = Path(csv_path) if csv_path is not None else TABULAR_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu bảng tại {path}. "
            "Hãy chạy notebook 01_prepare_data.ipynb trước!"
        )

    df = pd.read_csv(path)
    missing_cols = [c for c in FEATURE_COLUMNS + ["label", "split"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"File CSV thiếu các cột bắt buộc: {missing_cols}")

    if split is not None:
        sub = df[df["split"] == split].reset_index(drop=True)
        return sub[FEATURE_COLUMNS].copy(), sub["label"].astype(int).copy()

    result: Dict[str, Tuple[pd.DataFrame, pd.Series]] = {}
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp].reset_index(drop=True)
        result[sp] = (sub[FEATURE_COLUMNS].copy(), sub["label"].astype(int).copy())
    return result


def get_image_paths(
    dataset_dir: Union[str, Path],
    split: str = "train",
) -> List[Tuple[Path, int]]:
    """
    Quét thư mục ảnh chuẩn cấu trúc Ultralytics / ImageFolder:
        <dataset_dir>/<split>/0_alert/*.jpg
        <dataset_dir>/<split>/1_drowsy/*.jpg

    Args:
        dataset_dir: Thư mục gốc (vd: IMAGES_RGB_DIR hoặc IMAGES_ALIGNED_DIR).
        split: 'train', 'val' hoặc 'test'.

    Returns:
        Danh sách các cặp (Path ảnh, nhãn 0 hoặc 1) được sắp xếp ổn định.
    """
    split_dir = Path(dataset_dir) / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục ảnh tại {split_dir}. "
            "Hãy chạy notebook 01_prepare_data.ipynb trước!"
        )

    samples: List[Tuple[Path, int]] = []
    for label_id, folder_name in CLASS_FOLDER_NAMES.items():
        class_dir = split_dir / folder_name
        if not class_dir.exists():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in VALID_IMG_EXTS:
                samples.append((img_path, label_id))

    return samples


def get_demo_image_paths(label: int, limit: int = 10) -> List[Path]:
    """
    Tìm danh sách ảnh mẫu cho 1 lớp (0 = Tỉnh táo, 1 = Buồn ngủ) để minh họa trong Notebook.
    Ưu tiên `data/samples_raw/` (hoạt động trên mọi máy khi chia sẻ thư mục `data/`),
    sau đó fallback sang `data/splits.csv` hoặc `data/images_rgb/train/`.
    """
    folder = CLASS_FOLDER_NAMES[int(label)]
    found: List[Path] = []

    raw_dir = SAMPLES_RAW_DIR / folder
    if raw_dir.exists():
        found.extend(
            p for p in sorted(raw_dir.iterdir()) if p.is_file() and p.suffix.lower() in VALID_IMG_EXTS
        )

    if len(found) < limit and SPLITS_CSV.exists():
        try:
            df = pd.read_csv(SPLITS_CSV)
            for raw_p in df[df["label"] == int(label)]["image_path"].tolist():
                p = Path(raw_p)
                if p.exists():
                    found.append(p)
                    if len(found) >= limit:
                        break
        except Exception:
            pass

    if len(found) < limit:
        rgb_dir = IMAGES_RGB_DIR / "train" / folder
        if rgb_dir.exists():
            for p in sorted(rgb_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in VALID_IMG_EXTS:
                    found.append(p)
                    if len(found) >= limit:
                        break

    return found[:limit]


def get_ddamfn_transforms(
    is_train: bool = True,
    img_size: int = DDAMFN_IMG_SIZE,
) -> transforms.Compose:
    """
    Bộ tiền xử lý & tăng cường dữ liệu (Data Augmentation) chuẩn cho DDAMFN (112x112).

    Lưu ý: Ảnh đầu vào đã được căn chỉnh nằm ngang bằng align_face(), nên chỉ dùng
    phép lật ngang và biến đổi hình học nhẹ, tránh xoay mạnh làm hỏng hình học chuẩn.
    Biến đổi màu/độ sáng mạnh hơn và grayscale ngẫu nhiên giúp mô hình bớt dựa vào
    màu da, nền và ánh sáng (đặc trưng danh tính của từng tài xế trong tập DDD).
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=6, translate=(0.04, 0.04), scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3, hue=0.04),
                transforms.RandomGrayscale(p=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                # Đặt sau Normalize để vùng bị che có giá trị 0 (= màu trung bình), không phải màu đen.
                transforms.RandomErasing(p=0.25, scale=(0.02, 0.10), ratio=(0.5, 2.0)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class AlignedFaceDataset(Dataset):
    """
    PyTorch Dataset chuyên biệt cho Thành viên 3 (DDAMFN) trên tập ảnh căn chỉnh 112x112.
    """

    def __init__(
        self,
        split: str = "train",
        root_dir: Union[str, Path] = IMAGES_ALIGNED_DIR,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.samples = get_image_paths(self.root_dir, split=split)
        if len(self.samples) == 0:
            raise RuntimeError(
                f"Không có ảnh nào trong {self.root_dir / split}. "
                "Kiểm tra lại kết quả chạy 01_prepare_data.ipynb."
            )
        self.transform = (
            transform
            if transform is not None
            else get_ddamfn_transforms(is_train=(split == "train"))
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            image_rgb = img.convert("RGB")
        tensor = self.transform(image_rgb)
        return tensor, label
