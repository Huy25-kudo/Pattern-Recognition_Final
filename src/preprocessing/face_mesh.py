"""
Bộ trích xuất 468 điểm mốc khuôn mặt (MediaPipe Face Mesh) dùng chung cho cả 3 nhánh tiền xử lý.

Thiết kế:
- Chỉ làm duy nhất 1 việc: phát hiện khuôn mặt và trả về mảng tọa độ 468 điểm mốc `pts (468, 2)` theo pixel.
- Ba nhánh tiền xử lý riêng biệt (XGBoost, YOLO11n-cls, DDAMFN) sẽ tự biến đổi từ `(frame_bgr, pts)`
  theo đúng đặc thù của từng mô hình.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class FaceLandmarkExtractor:
    """Wrapper gọn nhẹ cho MediaPipe Face Mesh để phát hiện khuôn mặt & trả về 468 landmarks 2D."""

    def __init__(
        self,
        static_image_mode: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "Chưa cài đặt mediapipe. Hãy chạy: pip install -r requirements.txt"
            ) from exc

        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
            raise RuntimeError(
                "Phiên bản mediapipe hiện tại không hỗ trợ mp.solutions.face_mesh. "
                "Vui lòng cài mediapipe>=0.10.9,<0.10.21."
            )

        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def extract(self, frame_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """
        Trích xuất mảng tọa độ landmark shape `(N, 2)` float32 theo đơn vị pixel.
        Trả về `None` nếu không phát hiện khuôn mặt.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        img_h, img_w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        return np.array(
            [[lm.x * img_w, lm.y * img_h] for lm in face_landmarks.landmark],
            dtype=np.float32,
        )

    def close(self) -> None:
        if getattr(self, "_face_mesh", None) is not None:
            self._face_mesh.close()
            self._face_mesh = None

    def __enter__(self) -> "FaceLandmarkExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
