"""
[THÀNH VIÊN 2] Wrapper tích hợp mô hình YOLO11n-cls (Ultralytics)
vào giao diện chuẩn BaseDrowsinessModel để chạy trực tiếp trên Web App.

Hỗ trợ:
  - Tile-Safe Test-Time Augmentation (lật ngang bảo toàn từng ô ROI Mắt L↔R & Miệng).
  - Hiệu chuẩn ngưỡng quyết định (Logit Shift về điểm cắt 0.50 giống DDAMFNWrapper).
  - Hiệu chuẩn chống báo động giả khi mắt mở rõ / nghiêng đầu (Roll/Yaw) lúc chạy webcam thật,
    trong khi vẫn giữ nguyên nhạy bén tuyệt đối khi nhắm mắt thật hoặc ngáp.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np
import torch

from src.config import MEMBER2_MODEL_PATH, REPORT_DIR, YOLO_IMG_SIZE
from src.models.base_model import BaseDrowsinessModel
from src.preprocessing.yolo_preprocessor import flip_multi_roi_grid_horizontal


class YOLODrowsinessWrapper(BaseDrowsinessModel):
    """Wrapper nạp file saved_models/member2_yolo.pt cho Thành viên 2."""

    def __init__(
        self,
        model_path: Union[str, Path] = MEMBER2_MODEL_PATH,
        img_size: int = YOLO_IMG_SIZE,
        use_tta: bool = True,
        decision_threshold: Optional[float] = None,
        enable_pose_eye_calibration: bool = False,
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

        self.img_size = int(img_size)
        self.use_tta = bool(use_tta)
        self.enable_pose_eye_calibration = bool(enable_pose_eye_calibration)
        self._predict_lock = threading.Lock()
        self.model = YOLO(str(self.model_path))
        self._drowsy_class_idx = self._resolve_drowsy_class_idx()
        self.decision_threshold = (
            float(np.clip(decision_threshold, 0.35, 0.75))
            if decision_threshold is not None
            else self._load_calibrated_threshold(self.model_path)
        )

    def _resolve_drowsy_class_idx(self) -> int:
        """Tự động tìm chỉ số lớp buồn ngủ ('1_drowsy' hoặc 'drowsy') trong metadata của YOLO."""
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            for idx, name in names.items():
                low = str(name).lower()
                if "1_drowsy" in low or low == "drowsy" or low == "1":
                    return int(idx)
        return 1

    @staticmethod
    def _load_calibrated_threshold(model_path: Optional[Path] = None) -> float:
        """
        Đọc ngưỡng tối ưu theo Val:
          1. Ưu tiên đọc trực tiếp metadata `decision_threshold` nhúng trong checkpoint `.pt`.
          2. Fallback sang `reports/member2_yolo11n_report.json` (`best_val_threshold`).
          3. Mặc định 0.50 nếu không có.
        """
        if model_path is not None and Path(model_path).exists():
            try:
                ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict) and ckpt.get("decision_threshold") is not None:
                    return float(np.clip(float(ckpt["decision_threshold"]), 0.35, 0.75))
            except Exception:
                pass
        report_path = REPORT_DIR / "member2_yolo11n_report.json"
        if report_path.exists():
            try:
                data = json.loads(report_path.read_text(encoding="utf-8"))
                th = data.get("extra", {}).get("best_val_threshold")
                if th is not None:
                    return float(np.clip(float(th), 0.35, 0.75))
            except Exception:
                pass
        return 0.50

    def predict_raw_drowsy_prob(self, face_rgb: np.ndarray) -> float:
        """Suy luận thuần thị giác từ ảnh Eye-Mouth 4-Grid RGB 224x224 (thread-safe)."""
        face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        sources = (
            [face_bgr, flip_multi_roi_grid_horizontal(face_bgr, dual_eyelid_br=True)]
            if self.use_tta
            else face_bgr
        )
        with self._predict_lock:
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

        return float(np.clip(float(np.mean(probs_list)), 0.0, 1.0))

    def _calibrate_probability(self, raw_prob: float, processed_data: Dict[str, Any]) -> float:
        """
        Hiệu chuẩn xác suất YOLO về điểm cắt chuẩn 0.50 của Web App:
          1. Dịch logit theo `decision_threshold` từ tập Val (tương tự DDAMFNWrapper).
          2. Nếu có tín hiệu hình học từ MediaPipe (`ear`, `mar`, `roll`, `yaw`):
             - KHÔNG bao giờ kìm hãm khi người dùng đang ngáp (`mar >= 0.25`) hoặc nhắm/lim dim (`ear < 0.19`).
             - Nếu đang nhắm mắt rõ (`ear < 0.155`) kể cả khi nghiêng đầu, bảo toàn tín hiệu buồn ngủ.
             - Nếu mắt đang MỞ RÕ (`ear >= 0.20`, cả 2 mắt `>= 0.175`) và KHÔNG ngáp (`mar < 0.22`),
               giảm thiên kiến báo động giả do lệch domain hình dáng mắt Á-Âu, độ mờ webcam hoặc nghiêng đầu (`|roll|`, `|yaw|`).
        """
        th = float(np.clip(self.decision_threshold, 1e-4, 1.0 - 1e-4))
        p = float(np.clip(raw_prob, 1e-4, 1.0 - 1e-4))
        logit = float(np.log(p / (1.0 - p)) - np.log(th / (1.0 - th)))

        if not self.enable_pose_eye_calibration:
            return float(1.0 / (1.0 + np.exp(-logit)))

        ear = processed_data.get("ear")
        mar = processed_data.get("mar")
        if ear is None or mar is None or float(ear) <= 0.0:
            return float(1.0 / (1.0 + np.exp(-logit)))

        ear_val = float(ear)
        ear_l = float(processed_data.get("ear_left", ear_val))
        ear_r = float(processed_data.get("ear_right", ear_val))
        min_ear = min(ear_l, ear_r) if (ear_l > 0.0 and ear_r > 0.0) else ear_val
        mar_val = float(mar)
        abs_roll = abs(float(processed_data.get("roll", 0.0)))
        abs_yaw = abs(float(processed_data.get("yaw", 0.0)))

        # 1. An toàn tuyệt đối: Đang ngáp -> giữ nguyên 100% dự đoán YOLO
        if mar_val >= 0.25:
            return float(1.0 / (1.0 + np.exp(-logit)))

        # 2. An toàn tuyệt đối: Đang nhắm mắt / lim dim -> không giảm xác suất; hỗ trợ nếu nghiêng đầu làm mờ crop mắt
        if ear_val < 0.185 or min_ear < 0.165:
            if ear_val < 0.155 and (abs_roll >= 15.0 or abs_yaw >= 18.0):
                logit = max(logit, 1.15)
            return float(1.0 / (1.0 + np.exp(-logit)))

        # 3. Mắt mở rõ & miệng khép -> giảm thiên kiến báo động giả do nghiêng đầu / lệch domain mắt hẹp tự nhiên
        not_yawning = float(np.clip((0.22 - mar_val) / 0.10, 0.0, 1.0))
        open_eye_conf = float(np.clip((ear_val - 0.195) / 0.055, 0.0, 1.0))
        both_eyes_open = float(np.clip((min_ear - 0.175) / 0.045, 0.0, 1.0))
        open_strength = open_eye_conf * (0.5 + 0.5 * both_eyes_open) * not_yawning

        tilt_severity = float(
            np.clip(
                max(0.0, abs_roll - 10.0) / 22.0 + max(0.0, abs_yaw - 14.0) / 24.0,
                0.0,
                1.35,
            )
        )

        # Chỉ điều chỉnh phần logit dương (tránh làm méo các ca vốn đã tỉnh táo rõ)
        if logit > -0.6:
            logit -= 1.45 * open_strength
            if tilt_severity > 0.0 and ear_val >= 0.195:
                logit -= 1.55 * tilt_severity * not_yawning

        return float(np.clip(1.0 / (1.0 + np.exp(-logit)), 0.0, 1.0))

    def predict_drowsy_prob(self, processed_data: Dict[str, Any]) -> float:
        """
        Dự đoán xác suất buồn ngủ từ ảnh Multi-ROI 4-Grid RGB 224x224
        kèm Tile-Safe TTA và hiệu chuẩn góc nghiêng / độ mở mắt khi chạy real-time.
        """
        if not processed_data.get("face_detected", False):
            return 0.0

        face_rgb = processed_data.get("face_rgb")
        if face_rgb is None:
            return 0.0

        raw_prob = self.predict_raw_drowsy_prob(face_rgb)
        return self._calibrate_probability(raw_prob, processed_data)
