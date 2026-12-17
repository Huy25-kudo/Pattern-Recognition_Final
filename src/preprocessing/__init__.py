"""
Package tiền xử lý khuôn mặt đã tách riêng biệt cho từng mô hình:

- `FaceLandmarkExtractor` (`face_mesh.py`)          : Trích 468 điểm mốc MediaPipe dùng chung
- `TabularPreprocessor`   (`tabular_preprocessor.py`): [Model 1 - XGBoost] 7 đặc trưng EAR/MAR/Head Pose
- `YOLOPreprocessor`      (`yolo_preprocessor.py`)   : [Model 2 - YOLO11n-cls] Crop khung vuông RGB 224x224
- `DDAMFNPreprocessor`    (`ddamfn_preprocessor.py`) : [Model 3 - DDAMFN] Căn chỉnh 5 điểm ArcFace 112x112
- `FaceProcessor`                                    : Facade điều phối cả 3 nhánh trong 1 lần gọi MediaPipe
                                                       (dùng cho Backend REST API & WebSocket real-time).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from src.config import DDAMFN_IMG_SIZE, FACE_CROP_MARGIN, YOLO_IMG_SIZE
from src.preprocessing.ddamfn_preprocessor import ARCFACE_REF_5PTS, DDAMFNPreprocessor, align_face
from src.preprocessing.face_mesh import FaceLandmarkExtractor
from src.preprocessing.tabular_preprocessor import TabularPreprocessor
from src.preprocessing.yolo_preprocessor import (
    YOLOPreprocessor,
    YuNetFaceDetector,
    flip_multi_roi_grid_horizontal,
)

__all__ = [
    "ARCFACE_REF_5PTS",
    "align_face",
    "FaceLandmarkExtractor",
    "TabularPreprocessor",
    "YOLOPreprocessor",
    "YuNetFaceDetector",
    "flip_multi_roi_grid_horizontal",
    "DDAMFNPreprocessor",
    "FaceProcessor",
]


class FaceProcessor:
    """
    Facade điều phối 3 bộ tiền xử lý riêng biệt (`TabularPreprocessor`, `YOLOPreprocessor`,
    `DDAMFNPreprocessor`) trên cùng 1 lần chạy MediaPipe Face Mesh để tối ưu FPS real-time.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        yolo_size: int = YOLO_IMG_SIZE,
        aligned_size: int = DDAMFN_IMG_SIZE,
    ) -> None:
        self.extractor = FaceLandmarkExtractor(
            static_image_mode=static_image_mode,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.tabular = TabularPreprocessor()
        self.yolo = YOLOPreprocessor(output_size=yolo_size, margin=FACE_CROP_MARGIN)
        self.ddamfn = DDAMFNPreprocessor(output_size=aligned_size)

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        return {
            "face_detected": False,
            "face_rgb": None,
            "aligned_face": None,
            "landmark_vec": None,
            "ear": 0.0,
            "mar": 0.0,
            "ear_left": 0.0,
            "ear_right": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
            "roll": 0.0,
            "bbox": None,
            "landmarks_468": None,
            "landmarks_5pts": None,
        }

    def process(self, frame_bgr: Optional[np.ndarray]) -> Dict[str, Any]:
        """Chạy MediaPipe 1 lần rồi ủy quyền cho 3 bộ tiền xử lý riêng của từng mô hình."""
        pts = self.extractor.extract(frame_bgr)
        if pts is None or frame_bgr is None:
            return self._empty_result()

        tab_out = self.tabular.transform(frame_bgr, pts)
        yolo_out = self.yolo.transform(frame_bgr, pts)
        ddamfn_out = self.ddamfn.transform(frame_bgr, pts)

        return {
            "face_detected": True,
            "face_rgb": yolo_out["face_rgb"],
            "aligned_face": ddamfn_out["aligned_face"],
            "landmark_vec": tab_out["landmark_vec"],
            "ear": tab_out["ear"],
            "mar": tab_out["mar"],
            "ear_left": tab_out["ear_left"],
            "ear_right": tab_out["ear_right"],
            "pitch": tab_out["pitch"],
            "yaw": tab_out["yaw"],
            "roll": tab_out["roll"],
            "bbox": yolo_out["bbox"],
            "landmarks_468": pts,
            "landmarks_5pts": ddamfn_out["landmarks_5pts"],
        }

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self) -> "FaceProcessor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
