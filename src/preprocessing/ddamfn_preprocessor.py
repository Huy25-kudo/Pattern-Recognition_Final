"""
[MODEL 3 — DDAMFN] Module tiền xử lý riêng cho ảnh khuôn mặt căn chỉnh 5 điểm 112x112.

Đầu vào: Ảnh BGR + 468 điểm mốc khuôn mặt từ MediaPipe.
Đầu ra:
- Ảnh khuôn mặt đã căn chỉnh hình học bằng phép biến đổi tương tự (Similarity Affine Transform)
  theo hệ tọa độ chuẩn ArcFace/InsightFace kích thước `112x112` RGB uint8 (trục 2 mắt luôn nằm ngang).
- Tọa độ 5 điểm mốc gốc `(5, 2)` dùng để trực quan hóa.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.config import DDAMFN_IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.preprocessing.tabular_preprocessor import LEFT_EYE_IDX, RIGHT_EYE_IDX

# Tọa độ chuẩn ArcFace / InsightFace cho 5 điểm mốc trên khung 112x112
ARCFACE_REF_5PTS = np.array(
    [
        [38.2946, 51.6963],  # Tâm mắt bên trái ảnh
        [73.5318, 51.5014],  # Tâm mắt bên phải ảnh
        [56.0252, 71.7366],  # Đỉnh mũi
        [41.5493, 92.3655],  # Khóe miệng bên trái ảnh
        [70.7299, 92.2041],  # Khóe miệng bên phải ảnh
    ],
    dtype=np.float32,
)

NOSE_TIP_IDX = 1
OUTER_MOUTH_LEFT_IDX = 61
OUTER_MOUTH_RIGHT_IDX = 291


def align_face(
    image_bgr: np.ndarray,
    landmarks_5pts: np.ndarray,
    output_size: Tuple[int, int] = (DDAMFN_IMG_SIZE, DDAMFN_IMG_SIZE),
) -> np.ndarray:
    """
    Căn chỉnh khuôn mặt bằng `cv2.warpAffine` dựa trên 5 điểm mốc chuẩn
    (2 tâm mắt, đỉnh mũi, 2 khóe miệng) theo hệ tọa độ ArcFace/InsightFace.
    """
    src_pts = np.asarray(landmarks_5pts, dtype=np.float32).reshape(5, 2)

    out_w, out_h = int(output_size[0]), int(output_size[1])
    dst_pts = ARCFACE_REF_5PTS.copy()
    if (out_w, out_h) != (112, 112):
        dst_pts[:, 0] *= out_w / 112.0
        dst_pts[:, 1] *= out_h / 112.0

    transform_matrix, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if transform_matrix is None:
        transform_matrix = cv2.getAffineTransform(src_pts[:3], dst_pts[:3])

    return cv2.warpAffine(
        image_bgr,
        transform_matrix,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


class DDAMFNPreprocessor:
    """Bộ tiền xử lý độc lập cho Thành viên 3 (DDAMFN — Aligned Face 112x112)."""

    def __init__(self, output_size: int = DDAMFN_IMG_SIZE) -> None:
        self.output_size = int(output_size)

    @staticmethod
    def extract_5_landmarks(pts: np.ndarray) -> np.ndarray:
        """Lấy đúng 5 điểm mốc chuẩn từ mảng 468 landmarks của MediaPipe."""
        left_eye_center = np.mean(pts[LEFT_EYE_IDX], axis=0)
        right_eye_center = np.mean(pts[RIGHT_EYE_IDX], axis=0)
        nose_tip = pts[NOSE_TIP_IDX]
        mouth_left = pts[OUTER_MOUTH_LEFT_IDX]
        mouth_right = pts[OUTER_MOUTH_RIGHT_IDX]
        return np.stack(
            [left_eye_center, right_eye_center, nose_tip, mouth_left, mouth_right],
            axis=0,
        ).astype(np.float32)

    def transform(self, frame_bgr: np.ndarray, pts: np.ndarray) -> Dict[str, Any]:
        """Trích 5 điểm mốc và warpAffine về khuôn mặt căn chỉnh 112x112 RGB."""
        landmarks_5pts = self.extract_5_landmarks(pts)
        aligned_bgr = align_face(
            frame_bgr,
            landmarks_5pts,
            output_size=(self.output_size, self.output_size),
        )
        aligned_face = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        return {
            "aligned_face": aligned_face,
            "landmarks_5pts": landmarks_5pts,
        }

    @staticmethod
    def visualize_5pts(frame_bgr: np.ndarray, landmarks_5pts: np.ndarray) -> np.ndarray:
        """Vẽ 5 điểm mốc ArcFace + trục nối 2 mắt lên ảnh gốc (trả về RGB) để minh họa."""
        canvas = frame_bgr.copy()
        pts_int = landmarks_5pts.astype(int)
        # Vẽ đường nối 2 mắt để thấy góc nghiêng ban đầu trước khi căn chỉnh
        cv2.line(canvas, tuple(pts_int[0]), tuple(pts_int[1]), (0, 215, 255), 2)
        labels = ["L-Eye", "R-Eye", "Nose", "L-Mouth", "R-Mouth"]
        colors = [(0, 255, 120), (0, 255, 120), (0, 200, 255), (255, 120, 80), (255, 120, 80)]
        for (x, y), color, name in zip(pts_int, colors, labels):
            cv2.circle(canvas, (int(x), int(y)), 5, color, -1)
            cv2.putText(canvas, name, (int(x) + 6, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    @staticmethod
    def demo_training_tensors(
        aligned_rgb: np.ndarray,
        n_samples: int = 3,
    ) -> List[Tuple[str, np.ndarray, Tuple[int, ...]]]:
        """
        Áp dụng trực tiếp `get_ddamfn_transforms(is_train=True)` lên ảnh 112x112 và giải chuẩn hóa
        (denormalize) để hiển thị trong Notebook đúng các ảnh tăng cường được nạp vào mạng DDAMFN.
        """
        from src.data_loader import get_ddamfn_transforms

        train_tf = get_ddamfn_transforms(is_train=True, img_size=aligned_rgb.shape[0])
        pil_img = Image.fromarray(aligned_rgb.astype(np.uint8), mode="RGB")
        mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

        outputs: List[Tuple[str, np.ndarray, Tuple[int, ...]]] = []
        for idx in range(n_samples):
            tensor = train_tf(pil_img)  # (3, 112, 112)
            vis = tensor.permute(1, 2, 0).numpy() * std + mean
            vis = np.clip(vis, 0.0, 1.0)
            outputs.append((f"Train Augment #{idx + 1}\nTensor {tuple(tensor.shape)}", vis, tuple(tensor.shape)))
        return outputs
