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

import cv2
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


def enhance_low_light_bgr(
    frame_bgr: np.ndarray,
    dark_luma_threshold: float = 75.0,
    target_luma: float = 108.0,
) -> np.ndarray:
    """
    Tự động bù sáng cục bộ (Adaptive Gamma + LAB CLAHE nhẹ) CHỈ KHI khung hình quá tối
    (độ sáng trung bình < 75/255). Khung hình đủ sáng được giữ nguyên 100% (no-op) để
    không làm thay đổi phân phối dữ liệu huấn luyện chuẩn.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(gray.mean())
    if mean_luma >= dark_luma_threshold:
        return frame_bgr

    safe_luma = max(mean_luma, 14.0)
    gamma = float(np.clip(np.log(target_luma / 255.0) / np.log(safe_luma / 255.0), 0.40, 0.95))
    lut = np.power(np.arange(256, dtype=np.float32) / 255.0, gamma) * 255.0
    lut_u8 = np.clip(lut, 0.0, 255.0).astype(np.uint8)
    bright = cv2.LUT(frame_bgr, lut_u8)

    lab = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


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

    def process(
        self,
        frame_bgr: Optional[np.ndarray],
        include_work_frame: bool = False,
    ) -> Dict[str, Any]:
        """Chạy MediaPipe 1 lần (kèm bù sáng tự động nếu phòng quá tối) rồi ủy quyền cho 3 bộ tiền xử lý."""
        if frame_bgr is None or frame_bgr.size == 0:
            return self._empty_result()

        work_bgr = enhance_low_light_bgr(frame_bgr)
        pts = self.extractor.extract(work_bgr)
        if pts is None:
            return self._empty_result()

        tab_out = self.tabular.transform(work_bgr, pts)
        yolo_out = self.yolo.transform(work_bgr, pts)
        ddamfn_out = self.ddamfn.transform(work_bgr, pts)

        result: Dict[str, Any] = {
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
            "yolo_landmarks_5pts": yolo_out.get("landmarks_5pts"),
            "yolo_roll_deg": float(yolo_out.get("roll_deg", 0.0)),
            "yolo_detector": str(yolo_out.get("detector", "yunet")),
        }
        if include_work_frame:
            result["work_bgr"] = work_bgr
        return result

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self) -> "FaceProcessor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
