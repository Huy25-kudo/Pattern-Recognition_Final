"""
[THÀNH VIÊN 2] Wrapper tích hợp mô hình YOLO11n-cls (Ultralytics)
vào giao diện chuẩn BaseDrowsinessModel để chạy trực tiếp trên Web App.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import cv2
import numpy as np

from src.config import MEMBER2_MODEL_PATH, YOLO_IMG_SIZE
from src.models.base_model import BaseDrowsinessModel


class YOLODrowsinessWrapper(BaseDrowsinessModel):
    """Wrapper nạp file saved_models/member2_yolo.pt cho Thành viên 2."""

    def __init__(
        self,
        model_path: Union[str, Path] = MEMBER2_MODEL_PATH,
        img_size: int = YOLO_IMG_SIZE,
    ) -> None:
        super().__init__(
            model_path=model_path,
            display_name="Member 2 — YOLO11n-cls (RGB Face 224x224)",
        )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Chưa cài đặt ultralytics. Hãy chạy: pip install ultralytics"
            ) from exc

        self.img_size = img_size
        self.model = YOLO(str(self.model_path))
        self._drowsy_class_idx = self._resolve_drowsy_class_idx()

    def _resolve_drowsy_class_idx(self) -> int:
        """Tự động tìm chỉ số lớp buồn ngủ ('1_drowsy' hoặc 'drowsy') trong metadata của YOLO."""
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            for idx, name in names.items():
                low = str(name).lower()
                if "1_drowsy" in low or low == "drowsy" or low == "1":
                    return int(idx)
        return 1

    def predict_drowsy_prob(self, processed_data: Dict[str, Any]) -> float:
        """
        Dự đoán xác suất buồn ngủ từ ảnh khuôn mặt RGB 224x224.
        Lưu ý: Ultralytics quy ước numpy array đầu vào là BGR (chuẩn OpenCV),
        nên cần chuyển RGB -> BGR để đồng nhất 100% với ảnh huấn luyện trên đĩa.
        """
        if not processed_data.get("face_detected", False):
            return 0.0

        face_rgb = processed_data.get("face_rgb")
        if face_rgb is None:
            return 0.0

        face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        results = self.model.predict(
            source=face_bgr,
            imgsz=self.img_size,
            verbose=False,
        )
        if not results or results[0].probs is None:
            return 0.0

        probs = results[0].probs.data.detach().cpu().numpy()
        if self._drowsy_class_idx >= len(probs):
            return 0.0

        drowsy_prob = float(probs[self._drowsy_class_idx])
        return float(np.clip(drowsy_prob, 0.0, 1.0))
