"""
[MODEL 1 — XGBOOST] Module tiền xử lý riêng cho dữ liệu dạng bảng (Tabular Geometric Features).

Đầu vào: Ảnh BGR + 468 điểm mốc khuôn mặt từ MediaPipe.
Đầu ra: Vector 7 đặc trưng hình học `[EAR_left, EAR_right, EAR_avg, MAR, Pitch, Yaw, Roll]`.
Hỗ trợ thêm hàm `visualize()` vẽ trực quan đường viền mắt, miệng và điểm chuẩn PnP lên ảnh gốc
để biểu diễn trong Jupyter Notebook.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

from src.config import FEATURE_COLUMNS

# Chỉ số các điểm mốc MediaPipe Face Mesh cho mắt, miệng và tư thế đầu
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

MOUTH_LEFT_CORNER_IDX = 78
MOUTH_RIGHT_CORNER_IDX = 308
MOUTH_VERTICAL_PAIRS = [(82, 87), (13, 14), (312, 317)]

HEAD_POSE_IDX = [1, 152, 33, 263, 61, 291]
MODEL_3D_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],          # Đỉnh mũi (1)
        [0.0, -330.0, -65.0],     # Cằm (152)
        [-225.0, 170.0, -135.0],  # Đuôi mắt trái (33)
        [225.0, 170.0, -135.0],   # Đuôi mắt phải (263)
        [-150.0, -150.0, -125.0], # Khóe miệng trái (61)
        [150.0, -150.0, -125.0],  # Khóe miệng phải (291)
    ],
    dtype=np.float64,
)


def compute_ear(pts: np.ndarray, eye_indices: list[int]) -> float:
    """Tính Eye Aspect Ratio (EAR) từ 6 điểm mốc quanh mắt."""
    p1, p2, p3, p4, p5, p6 = pts[eye_indices]
    vertical_1 = float(np.linalg.norm(p2 - p6))
    vertical_2 = float(np.linalg.norm(p3 - p5))
    horizontal = float(np.linalg.norm(p1 - p4))
    return (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)


def compute_mar(pts: np.ndarray) -> float:
    """Tính Mouth Aspect Ratio (MAR) từ 3 cặp điểm dọc và 2 khóe miệng ngang."""
    vertical_sum = sum(
        float(np.linalg.norm(pts[top] - pts[bottom]))
        for top, bottom in MOUTH_VERTICAL_PAIRS
    )
    horizontal = float(
        np.linalg.norm(pts[MOUTH_LEFT_CORNER_IDX] - pts[MOUTH_RIGHT_CORNER_IDX])
    )
    return (vertical_sum / len(MOUTH_VERTICAL_PAIRS)) / (horizontal + 1e-6)


def compute_head_pose(pts: np.ndarray, img_w: int, img_h: int) -> Tuple[float, float, float]:
    """Ước lượng góc xoay đầu (Pitch, Yaw, Roll — đơn vị độ) bằng Perspective-n-Point (PnP)."""
    image_2d_points = pts[HEAD_POSE_IDX].astype(np.float64)
    focal_length = float(img_w)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, img_w / 2.0],
            [0.0, focal_length, img_h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vec, _ = cv2.solvePnP(
        MODEL_3D_POINTS,
        image_2d_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rotation_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    return float(angles[0]), float(angles[1]), float(angles[2])


class TabularPreprocessor:
    """
    Bộ tiền xử lý độc lập cho Thành viên 1 (XGBoost).
    Biến đổi tọa độ landmark khuôn mặt thành vector 7 đặc trưng hình học.
    """

    feature_names = FEATURE_COLUMNS

    def transform(self, frame_bgr: np.ndarray, pts: np.ndarray) -> Dict[str, Any]:
        """Trích xuất 7 đặc trưng hình học từ ảnh BGR và 468 landmarks."""
        img_h, img_w = frame_bgr.shape[:2]
        ear_left = compute_ear(pts, LEFT_EYE_IDX)
        ear_right = compute_ear(pts, RIGHT_EYE_IDX)
        ear_avg = (ear_left + ear_right) / 2.0
        mar = compute_mar(pts)
        pitch, yaw, roll = compute_head_pose(pts, img_w, img_h)

        landmark_vec = np.array(
            [ear_left, ear_right, ear_avg, mar, pitch, yaw, roll],
            dtype=np.float32,
        )
        return {
            "landmark_vec": landmark_vec,
            "features_dict": {
                "EAR_left": float(ear_left),
                "EAR_right": float(ear_right),
                "EAR_avg": float(ear_avg),
                "MAR": float(mar),
                "Pitch": float(pitch),
                "Yaw": float(yaw),
                "Roll": float(roll),
            },
            "ear": float(ear_avg),
            "ear_left": float(ear_left),
            "ear_right": float(ear_right),
            "mar": float(mar),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "roll": float(roll),
        }

    def visualize(self, frame_bgr: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """
        Vẽ minh họa các điểm đo EAR (mắt xanh lá), MAR (miệng cam) và 6 điểm PnP (xanh dương)
        lên bản sao ảnh RGB để trình bày trong Notebook.
        """
        canvas = frame_bgr.copy()

        # Vẽ đa giác 2 mắt (EAR)
        for eye_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
            eye_poly = pts[eye_idx].astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [eye_poly], isClosed=True, color=(80, 220, 100), thickness=2)
            for idx in eye_idx:
                x, y = int(pts[idx, 0]), int(pts[idx, 1])
                cv2.circle(canvas, (x, y), 2, (0, 255, 128), -1)

        # Vẽ các đoạn đo miệng (MAR)
        p_left = tuple(pts[MOUTH_LEFT_CORNER_IDX].astype(int))
        p_right = tuple(pts[MOUTH_RIGHT_CORNER_IDX].astype(int))
        cv2.line(canvas, p_left, p_right, (0, 180, 255), 2)
        for top, bot in MOUTH_VERTICAL_PAIRS:
            cv2.line(
                canvas,
                tuple(pts[top].astype(int)),
                tuple(pts[bot].astype(int)),
                (0, 120, 255),
                2,
            )

        # Vẽ 6 điểm mốc ước lượng góc xoay đầu (PnP)
        for idx in HEAD_POSE_IDX:
            x, y = int(pts[idx, 0]), int(pts[idx, 1])
            cv2.circle(canvas, (x, y), 4, (255, 160, 40), -1)

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
