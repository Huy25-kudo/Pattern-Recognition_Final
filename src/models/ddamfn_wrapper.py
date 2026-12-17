"""
[THÀNH VIÊN 3] Wrapper tích hợp mô hình DDAMFN (PyTorch)
vào giao diện chuẩn BaseDrowsinessModel để chạy trực tiếp trên Web App.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.config import DDAMFN_IMG_SIZE, MEMBER3_MODEL_PATH
from src.data_loader import get_ddamfn_transforms
from src.models.base_model import BaseDrowsinessModel
from src.models.ddamfn_arch import DDAMFN, DDAMFNInferenceRunner


class DDAMFNWrapper(BaseDrowsinessModel):
    """Wrapper nạp file saved_models/member3_ddamfn.pt cho Thành viên 3."""

    def __init__(
        self,
        model_path: Union[str, Path] = MEMBER3_MODEL_PATH,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            model_path=model_path,
            display_name="Member 3 — DDAMFN (Aligned Face 112x112)",
        )
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.transform = get_ddamfn_transforms(is_train=False, img_size=DDAMFN_IMG_SIZE)

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)
        self.decision_threshold = 0.5
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            num_classes = int(checkpoint.get("num_classes", 2))
            num_head = int(checkpoint.get("num_head", 2))
            dropout = float(checkpoint.get("dropout", 0.2))
            self.decision_threshold = float(checkpoint.get("decision_threshold", 0.5))
            state_dict = checkpoint["model_state_dict"]
        else:
            num_classes = 2
            num_head = 2
            dropout = 0.2
            state_dict = checkpoint

        self.model = DDAMFN(
            num_classes=num_classes,
            num_head=num_head,
            dropout=dropout,
        ).to(self.device)
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Checkpoint {self.model_path} không khớp kiến trúc DDAMFN hiện tại "
                "(có thể là checkpoint của phiên bản cũ). Hãy huấn luyện lại bằng "
                "`python -m src.training.train_ddamfn`."
            ) from exc
        self.model.eval()
        # Gộp Conv+BN và dùng CUDA Graph (nếu có GPU) để giảm latency mỗi frame.
        self.runner = DDAMFNInferenceRunner(self.model, self.device)

    @torch.no_grad()
    def predict_drowsy_prob(self, processed_data: Dict[str, Any]) -> float:
        """
        Dự đoán xác suất buồn ngủ từ ảnh khuôn mặt đã căn chỉnh RGB 112x112.
        """
        if not processed_data.get("face_detected", False):
            return 0.0

        aligned_face = processed_data.get("aligned_face")
        if aligned_face is None:
            return 0.0

        pil_img = Image.fromarray(aligned_face.astype(np.uint8), mode="RGB")
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        logits = self.runner(tensor)
        probs = F.softmax(logits, dim=1)
        drowsy_prob = float(probs[0, 1].item())
        # Map the calibrated operating point to the application's standard 0.5 cutoff.
        # At raw probability == decision_threshold, calibrated probability is exactly 0.5.
        threshold = float(np.clip(self.decision_threshold, 1e-6, 1.0 - 1e-6))
        p = float(np.clip(drowsy_prob, 1e-6, 1.0 - 1e-6))
        calibrated_logit = np.log(p / (1.0 - p)) - np.log(threshold / (1.0 - threshold))
        drowsy_prob = float(1.0 / (1.0 + np.exp(-calibrated_logit)))
        return float(np.clip(drowsy_prob, 0.0, 1.0))
