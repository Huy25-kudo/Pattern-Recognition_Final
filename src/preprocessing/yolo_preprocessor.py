"""
[MODEL 2 — YOLO11n-cls] Module tiền xử lý riêng cho ảnh khuôn mặt RGB 224x224.

Đầu vào: Ảnh BGR + 468 điểm mốc khuôn mặt từ MediaPipe.
Đầu ra:
- Ảnh khuôn mặt crop vuông (có mở rộng biên `margin`) và resize về `224x224` RGB uint8.
- Tọa độ khung bao khuôn mặt `bbox = (x1, y1, x2, y2)`.
Hỗ trợ thêm hàm `visualize_crop()` và `demo_training_augmentations()` để biểu diễn trực quan
trong Notebook: Ảnh gốc -> Khung crop -> Ảnh 224x224 -> Biến thể ảnh huấn luyện YOLO.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from src.config import FACE_CROP_MARGIN, YOLO_IMG_SIZE


class YOLOPreprocessor:
    """Bộ tiền xử lý độc lập cho Thành viên 2 (YOLO11n-cls — RGB Face 224x224)."""

    def __init__(
        self,
        output_size: int = YOLO_IMG_SIZE,
        margin: float = FACE_CROP_MARGIN,
    ) -> None:
        self.output_size = int(output_size)
        self.margin = float(margin)

    def compute_square_bbox(
        self,
        image_shape: Tuple[int, ...],
        pts: np.ndarray,
    ) -> Tuple[int, int, int, int]:
        """Tính khung vuông bao trọn khuôn mặt có mở rộng biên margin."""
        h, w = image_shape[:2]
        x_min, y_min = np.min(pts[:, 0]), np.min(pts[:, 1])
        x_max, y_max = np.max(pts[:, 0]), np.max(pts[:, 1])

        box_w = x_max - x_min
        box_h = y_max - y_min
        side = max(box_w, box_h) * (1.0 + 2.0 * self.margin)
        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0

        x1 = max(0, int(round(cx - side / 2.0)))
        y1 = max(0, int(round(cy - side / 2.0)))
        x2 = min(w, int(round(cx + side / 2.0)))
        y2 = min(h, int(round(cy + side / 2.0)))
        return (x1, y1, x2, y2)

    def transform(self, frame_bgr: np.ndarray, pts: np.ndarray) -> Dict[str, Any]:
        """Cắt khung vuông khuôn mặt, resize 224x224 và chuyển sang RGB."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.compute_square_bbox(frame_bgr.shape, pts)

        if x2 <= x1 or y2 <= y1:
            crop_bgr = cv2.resize(
                frame_bgr,
                (self.output_size, self.output_size),
                interpolation=cv2.INTER_LINEAR,
            )
            bbox = (0, 0, w, h)
        else:
            crop = frame_bgr[y1:y2, x1:x2]
            crop_bgr = cv2.resize(
                crop,
                (self.output_size, self.output_size),
                interpolation=cv2.INTER_LINEAR,
            )
            bbox = (x1, y1, x2, y2)

        face_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return {"face_rgb": face_rgb, "bbox": bbox}

    def visualize_crop(self, frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Vẽ khung vuông crop khuôn mặt lên ảnh gốc (trả về RGB) để minh họa trong Notebook."""
        canvas = frame_bgr.copy()
        x1, y1, x2, y2 = bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 120), 3)
        cv2.putText(
            canvas,
            f"Crop +{int(self.margin * 100)}% -> {self.output_size}x{self.output_size}",
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 140),
            2,
        )
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    @staticmethod
    def demo_training_augmentations(face_rgb: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        """
        Minh họa các phép tăng cường dữ liệu (Data Augmentation) mà YOLO11n-cls áp dụng
        trong quá trình huấn luyện (lật ngang, thay đổi độ sáng HSV, phóng to/cắt ngẫu nhiên).
        """
        h, w = face_rgb.shape[:2]
        flipped = cv2.flip(face_rgb, 1)

        # Thay đổi sáng/tương phản (HSV value jitter)
        hsv = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.25, 0, 255)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.15, 0, 255)
        bright_aug = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        # Random scale/crop nhẹ (zoom 115%)
        pad = int(h * 0.08)
        zoomed = cv2.resize(
            face_rgb[pad : h - pad, pad : w - pad],
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

        # Random erasing nhẹ (giả lập che khuất kính/bóng tối)
        erased = face_rgb.copy()
        erased[int(h * 0.65) : int(h * 0.85), int(w * 0.15) : int(w * 0.45)] = 114

        return [
            ("Lật ngang (fliplr)", flipped),
            ("Đổi sáng/màu (HSV)", bright_aug),
            ("Scale / Crop nhẹ", zoomed),
            ("Random Erasing", erased),
        ]
