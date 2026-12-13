"""
Giao diện trừu tượng (Abstract Interface) chuẩn hóa giữa 3 mô hình và Web App.

Mọi mô hình của 3 thành viên (XGBoost, YOLO11n-cls, DDAMFN) bắt buộc kế thừa
BaseDrowsinessModel và cài đặt hàm `predict_drowsy_prob(processed_data) -> float`.
Nhờ đó, backend web/app.py có thể chuyển đổi nóng (plug-and-play) giữa 3 mô hình
mà không cần sửa bất kỳ dòng code giao diện nào.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Union

from src.config import DROWSY_PROB_THRESHOLD


class BaseDrowsinessModel(ABC):
    """Lớp cơ sở quy định hợp đồng giao tiếp cho tất cả các mô hình phát hiện buồn ngủ."""

    def __init__(self, model_path: Union[str, Path], display_name: str) -> None:
        self.model_path = Path(model_path)
        self.display_name = display_name
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file trọng số cho {self.display_name} tại: {self.model_path}"
            )

    @abstractmethod
    def predict_drowsy_prob(self, processed_data: Dict[str, Any]) -> float:
        """
        Dự đoán xác suất buồn ngủ (lớp 1) từ dữ liệu đã tiền xử lý bởi FaceProcessor.

        Args:
            processed_data: Output dictionary từ FaceProcessor.process(frame_bgr), gồm:
                - 'face_detected': bool
                - 'face_rgb': np.ndarray (224, 224, 3) RGB uint8
                - 'aligned_face': np.ndarray (112, 112, 3) RGB uint8
                - 'landmark_vec': np.ndarray (7,) float32
                - 'ear': float
                - 'mar': float

        Returns:
            Xác suất buồn ngủ dạng float trong đoạn [0.0, 1.0].
        """
        raise NotImplementedError

    def predict_label(
        self,
        processed_data: Dict[str, Any],
        threshold: float = DROWSY_PROB_THRESHOLD,
    ) -> int:
        """Trả về nhãn nhị phân 0 (Tỉnh táo) hoặc 1 (Buồn ngủ) theo ngưỡng threshold."""
        prob = self.predict_drowsy_prob(processed_data)
        return int(prob >= threshold)
