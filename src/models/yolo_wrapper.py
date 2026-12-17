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
from src.preprocessing.yolo_preprocessor import flip_multi_roi_grid_horizontal


class YOLODrowsinessWrapper(BaseDrowsinessModel):
    """Wrapper nạp file saved_models/member2_yolo.pt cho Thành viên 2."""

    def __init__(
        self,
        model_path: Union[str, Path] = MEMBER2_MODEL_PATH,
        img_size: int = YOLO_IMG_SIZE,
        use_tta: bool = False,
    ) -> None:
        super().__init__(
            model_path=model_path,
            display_name="Member 2 — YOLO11n-cls (YuNet Eye-Mouth Grayscale 224x224)",
        )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Chưa cài đặt ultralytics. Hãy chạy: pip install ultralytics"
            ) from exc

        self.img_size = img_size
        self.use_tta = bool(use_tta)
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
        Dự đoán xác suất buồn ngủ từ ảnh Multi-ROI 4-Grid RGB 224x224.
        Hỗ trợ Tile-Safe Test-Time Augmentation (trung bình ảnh gốc + lật ngang đúng từng ô).
        """
        if not processed_data.get("face_detected", False):
            return 0.0

        face_rgb = processed_data.get("face_rgb")
        if face_rgb is None:
            return 0.0

        face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        sources = (
            [face_bgr, flip_multi_roi_grid_horizontal(face_bgr, dual_eyelid_br=True)]
            if self.use_tta
            else face_bgr
        )
        results = self.model.predict(
            source=sources,
            imgsz=self.img_size,
            verbose=False,
        )
        if not results or results[0].probs is None:
            return 0.0

        probs_list = []
        for res in results:
            if res.probs is None:
                continue
            p_vec = res.probs.data.detach().cpu().numpy()
            if self._drowsy_class_idx < len(p_vec):
                probs_list.append(float(p_vec[self._drowsy_class_idx]))

        if not probs_list:
            return 0.0

        drowsy_prob = float(np.mean(probs_list))
        return float(np.clip(drowsy_prob, 0.0, 1.0))
