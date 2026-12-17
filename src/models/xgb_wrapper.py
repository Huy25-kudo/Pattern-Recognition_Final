"""
[THÀNH VIÊN 1] Wrapper tích hợp mô hình XGBoost (Pipeline StandardScaler + XGBClassifier)
vào giao diện chuẩn BaseDrowsinessModel để chạy trực tiếp trên Web App.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, MEMBER1_MODEL_PATH
from src.models.base_model import BaseDrowsinessModel


class XGBDrowsinessWrapper(BaseDrowsinessModel):
    """Wrapper nạp file saved_models/member1_xgb.joblib cho Thành viên 1."""

    def __init__(
        self,
        model_path: Union[str, Path] = MEMBER1_MODEL_PATH,
    ) -> None:
        super().__init__(
            model_path=model_path,
            display_name="Member 1 — XGBoost (Tabular EAR/MAR/Pose)",
        )
        self.pipeline = joblib.load(self.model_path)

        # Xác định đúng vị trí cột xác suất của lớp 1 (Buồn ngủ)
        classes = list(getattr(self.pipeline, "classes_", [0, 1]))
        self._drowsy_col_idx = classes.index(1) if 1 in classes else 1
        self._expects_feature_names = hasattr(self.pipeline, "feature_names_in_")
        self.decision_threshold = float(
            np.clip(getattr(self.pipeline, "decision_threshold_", 0.50), 1e-4, 1.0 - 1e-4)
        )

    def predict_drowsy_prob(self, processed_data: Dict[str, Any]) -> float:
        """
        Dự đoán xác suất buồn ngủ từ vector 7 đặc trưng hình học:
        [EAR_left, EAR_right, EAR_avg, MAR, Pitch, Yaw, Roll].
        """
        if not processed_data.get("face_detected", False):
            return 0.0

        landmark_vec = processed_data.get("landmark_vec")
        if landmark_vec is None:
            return 0.0

        arr = np.asarray(landmark_vec, dtype=np.float32).reshape(1, -1)
        if arr.shape[1] != len(FEATURE_COLUMNS):
            return 0.0

        # Tránh cảnh báo tên cột của scikit-learn nếu Pipeline được train trên DataFrame
        if self._expects_feature_names:
            cols = list(self.pipeline.feature_names_in_)
            features: Any = pd.DataFrame(arr, columns=cols)
        else:
            features = arr

        proba = self.pipeline.predict_proba(features)
        drowsy_prob = float(proba[0, self._drowsy_col_idx])
        if abs(self.decision_threshold - 0.50) > 1e-4:
            p = float(np.clip(drowsy_prob, 1e-6, 1.0 - 1e-6))
            th = self.decision_threshold
            calibrated_logit = np.log(p / (1.0 - p)) - np.log(th / (1.0 - th))
            drowsy_prob = float(1.0 / (1.0 + np.exp(-calibrated_logit)))
        return float(np.clip(drowsy_prob, 0.0, 1.0))