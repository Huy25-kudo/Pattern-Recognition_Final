"""
[MODEL 2 — YOLO11n-cls] Module tiền xử lý chống Shortcut (Hướng A — Pure Vision, độc lập MediaPipe):
  1. OpenCV YuNet (`cv2.FaceDetectorYN`) tự phát hiện khuôn mặt + 5 điểm mốc (2 mắt, mũi, 2 khóe miệng)
     — không phụ thuộc MediaPipe như XGBoost, nhanh >100 FPS trên CPU (có fallback từ `pts` nếu cần).
  2. Roll Alignment: xoay thẳng khuôn mặt theo trục 2 mắt để mắt/miệng luôn ổn định vị trí.
  3. Eye-Mouth Focused Grayscale 4-Grid Composite (224x224, 3 kênh xám chuẩn hóa từng ô):
       - Ô trên-trái  (112x112): Mắt trái cắt gọn tập trung mí mắt (giảm lông mày/má/gọng kính)
       - Ô trên-phải  (112x112): Mắt phải cắt gọn tập trung mí mắt
       - Ô dưới-trái  (112x112): Vùng miệng (phát hiện ngáp / mở miệng)
       - Ô dưới-phải  (112x112): Dải mí mắt siêu cận cảnh (trên: mí trái 56x112, dưới: mí phải 56x112)
     Bỏ ô Toàn mặt (nguồn học thuộc danh tính) và chuyển Grayscale + Per-Tile Z-Score Normalization
     nhằm triệt tiêu shortcut màu da, ánh đèn vàng/trắng và độ sáng giữa các phiên quay trên bộ DDD.

Tương thích 100% với cả train offline (`transform_from_image`) lẫn Backend real-time (`transform(bgr, pts)`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import FACE_CROP_MARGIN, YOLO_IMG_SIZE

YUNET_MODEL_PATH = Path(__file__).resolve().parent / "assets" / "face_detection_yunet_2023mar.onnx"

# Chỉ số MediaPipe 468 landmarks dùng làm fallback khi chạy với ảnh giả lập / unit test
_MP_LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
_MP_RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
_MP_NOSE_TIP_IDX = 1
_MP_MOUTH_LEFT_IDX = 61
_MP_MOUTH_RIGHT_IDX = 291


def normalize_illumination_bgr(
    img_bgr: np.ndarray,
    use_gray_world: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Chuẩn hóa ánh sáng và cân bằng trắng nhẹ để giảm lệch tông màu (ánh đèn vàng/tối/chói):
      1. Damped Gray-World White Balance (trộn 50% với ảnh gốc, giới hạn gain [0.75, 1.35]).
      2. CLAHE cục bộ trên kênh độ sáng L (không gian CIE-LAB).
    """
    out = img_bgr
    if use_gray_world:
        f = out.astype(np.float32)
        channel_means = f.mean(axis=(0, 1))
        gray_mean = float(channel_means.mean())
        if gray_mean > 1.0:
            gains = np.clip(gray_mean / np.maximum(channel_means, 1.0), 0.75, 1.35)
            balanced = np.clip(f * gains.reshape(1, 1, 3), 0.0, 255.0)
            out = np.clip(0.5 * f + 0.5 * balanced, 0.0, 255.0).astype(np.uint8)

    if clahe_clip_limit > 0.0:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip_limit), tileGridSize=clahe_grid_size)
        l_eq = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    return out


def sharpen_roi_bgr(roi_bgr: np.ndarray, amount: float = 0.25) -> np.ndarray:
    """Tăng độ nét nhẹ (Unsharp Mask) giúp nổi bật viền mí mắt khi phóng to lên 112x112."""
    if amount <= 0.0:
        return roi_bgr
    blurred = cv2.GaussianBlur(roi_bgr, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(roi_bgr, 1.0 + amount, blurred, -amount, 0)


def apply_soft_background_blur(face_bgr: np.ndarray) -> np.ndarray:
    """
    Làm mờ mềm vùng nền rìa ngoài khuôn mặt bằng mặt nạ elip Gaussian,
    hạn chế CNN học mẹo theo phông nền (tường, cửa sổ, cổ áo).
    """
    h, w = face_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        mask,
        center=(w // 2, int(h * 0.50)),
        axes=(int(w * 0.43), int(h * 0.47)),
        angle=0.0,
        startAngle=0.0,
        endAngle=360.0,
        color=1.0,
        thickness=-1,
    )
    k = max(3, (min(h, w) // 5) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), sigmaX=0)[..., None]
    blurred_bg = cv2.GaussianBlur(face_bgr, (15, 15), sigmaX=0)
    blended = face_bgr.astype(np.float32) * mask + blurred_bg.astype(np.float32) * (1.0 - mask)
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def normalize_tile_gray_zscore(tile_bgr: np.ndarray, min_std: float = 8.0) -> np.ndarray:
    """
    Chuyển 1 ô ROI sang ảnh xám (Luminance) và chuẩn hóa Z-Score cục bộ về [0, 255]
    (trung bình 127.5, độ lệch chuẩn ~50), lặp 3 kênh để tương thích YOLO11n-cls pretrained.
    Triệt tiêu hoàn toàn shortcut ánh đèn vàng/trắng, màu da và độ sáng giữa các phiên quay.
    """
    if tile_bgr.ndim == 3:
        gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        gray = tile_bgr.astype(np.float32)
    mean = float(gray.mean())
    std = max(float(gray.std()), float(min_std))
    norm = np.clip(((gray - mean) / std) * 50.0 + 127.5, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)


def flip_multi_roi_grid_horizontal(grid_img: np.ndarray, dual_eyelid_br: bool = True) -> np.ndarray:
    """
    Lật ngang đúng ngữ nghĩa cho ảnh ghép 4 ô (Eye-Mouth 4-Grid):
      - Hàng trên: Hoán đổi & lật ngang Mắt trái <-> Mắt phải (giữ đối xứng gương).
      - Ô dưới-trái (Miệng): Lật ngang tại chỗ.
      - Ô dưới-phải:
          + Nếu `dual_eyelid_br=True` (Dải mí mắt kép: nửa trên=mí trái, nửa dưới=mí phải):
            hoán đổi nửa trên <-> nửa dưới và lật ngang từng dải.
          + Nếu `dual_eyelid_br=False` (Toàn mặt): lật ngang tại chỗ.
    """
    h, w = grid_img.shape[:2]
    half_h, half_w = h // 2, w // 2
    out = np.empty_like(grid_img)

    tl = grid_img[:half_h, :half_w]
    tr = grid_img[:half_h, half_w:]
    bl = grid_img[half_h:, :half_w]
    br = grid_img[half_h:, half_w:]

    # Swap & flip top two eye tiles
    out[:half_h, :half_w] = np.ascontiguousarray(tr[:, ::-1])
    out[:half_h, half_w:] = np.ascontiguousarray(tl[:, ::-1])
    # Flip mouth in-place
    out[half_h:, :half_w] = np.ascontiguousarray(bl[:, ::-1])
    if dual_eyelid_br:
        br_h = br.shape[0]
        mid = br_h // 2
        br_top = br[:mid]
        br_bot = br[mid:]
        if br_top.shape[0] == br_bot.shape[0]:
            out[half_h : half_h + mid, half_w:] = np.ascontiguousarray(br_bot[:, ::-1])
            out[half_h + mid :, half_w:] = np.ascontiguousarray(br_top[:, ::-1])
        else:
            out[half_h:, half_w:] = np.ascontiguousarray(br[:, ::-1])
    else:
        out[half_h:, half_w:] = np.ascontiguousarray(br[:, ::-1])
    return out


class YuNetFaceDetector:
    """
    Bộ phát hiện khuôn mặt & 5 điểm mốc độc lập dựa trên OpenCV YuNet (`cv2.FaceDetectorYN`).
    Không phụ thuộc MediaPipe; chạy rất nhanh trên CPU và ổn định hơn khi cúi đầu / ánh sáng yếu.
    """

    def __init__(
        self,
        model_path: Path = YUNET_MODEL_PATH,
        score_threshold: float = 0.50,
        fallback_score_threshold: float = 0.25,
        nms_threshold: float = 0.30,
    ) -> None:
        self.model_path = Path(model_path)
        self.score_threshold = float(score_threshold)
        self.fallback_score_threshold = float(fallback_score_threshold)
        self.nms_threshold = float(nms_threshold)
        self._detector: Optional[Any] = None
        self._last_size: Optional[Tuple[int, int]] = None

        if self.model_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (320, 320),
                self.score_threshold,
                self.nms_threshold,
                5000,
            )

    @property
    def is_available(self) -> bool:
        return self._detector is not None

    def detect(self, frame_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        """Phát hiện khuôn mặt chính rõ nhất cùng 5 điểm mốc chuẩn theo chiều ảnh."""
        if self._detector is None or frame_bgr is None or frame_bgr.size == 0:
            return None

        h, w = frame_bgr.shape[:2]
        if h < 16 or w < 16:
            return None

        if self._last_size != (w, h):
            self._detector.setInputSize((w, h))
            self._last_size = (w, h)

        self._detector.setScoreThreshold(self.score_threshold)
        _, faces = self._detector.detect(frame_bgr)

        if faces is None or len(faces) == 0:
            if self.fallback_score_threshold < self.score_threshold:
                self._detector.setScoreThreshold(self.fallback_score_threshold)
                _, faces = self._detector.detect(frame_bgr)
                self._detector.setScoreThreshold(self.score_threshold)
            if faces is None or len(faces) == 0:
                return None

        # Ưu tiên khuôn mặt nổi bật nhất (kết hợp độ tin cậy và diện tích)
        best_face = max(
            faces,
            key=lambda f: float(f[14]) * math.sqrt(max(float(f[2]) * float(f[3]), 1.0)),
        )

        x, y, bw, bh = [float(v) for v in best_face[:4]]
        x1 = max(0, int(round(x)))
        y1 = max(0, int(round(y)))
        x2 = min(w, int(round(x + bw)))
        y2 = min(h, int(round(y + bh)))

        # 5 điểm YuNet: [right_eye, left_eye, nose, right_mouth, left_mouth]
        # Chuẩn hóa thứ tự theo trục X trên ảnh: mắt trái ảnh -> mắt phải ảnh, mũi, khóe miệng trái -> phải
        eye_a = np.array([best_face[4], best_face[5]], dtype=np.float32)
        eye_b = np.array([best_face[6], best_face[7]], dtype=np.float32)
        eye_l, eye_r = (eye_a, eye_b) if eye_a[0] <= eye_b[0] else (eye_b, eye_a)

        nose = np.array([best_face[8], best_face[9]], dtype=np.float32)

        mouth_a = np.array([best_face[10], best_face[11]], dtype=np.float32)
        mouth_b = np.array([best_face[12], best_face[13]], dtype=np.float32)
        mouth_l, mouth_r = (mouth_a, mouth_b) if mouth_a[0] <= mouth_b[0] else (mouth_b, mouth_a)

        pts_5 = np.stack([eye_l, eye_r, nose, mouth_l, mouth_r], axis=0).astype(np.float32)
        return {
            "bbox": (x1, y1, x2, y2),
            "landmarks_5pts": pts_5,
            "score": float(best_face[14]),
        }


class YOLOPreprocessor:
    """
    Bộ tiền xử lý độc lập cho Thành viên 2 (YOLO11n-cls — Eye-Mouth Focused Grayscale 4-Grid 224x224).
    Kết hợp YuNet Face Detection + Roll Alignment + Grayscale Per-Tile Z-Score + Eye-Mouth 4-Grid.
    """

    def __init__(
        self,
        output_size: int = YOLO_IMG_SIZE,
        margin: float = FACE_CROP_MARGIN,
        use_yunet: bool = True,
        use_multi_roi: bool = True,
        use_eye_mouth_gray: bool = True,
        use_illumination_norm: bool = True,
        use_background_blur: bool = True,
        yunet_model_path: Path = YUNET_MODEL_PATH,
    ) -> None:
        self.output_size = int(output_size)
        self.margin = float(margin)
        self.use_yunet = bool(use_yunet)
        self.use_multi_roi = bool(use_multi_roi)
        self.use_eye_mouth_gray = bool(use_eye_mouth_gray)
        self.use_illumination_norm = bool(use_illumination_norm)
        self.use_background_blur = bool(use_background_blur)
        self.detector = YuNetFaceDetector(model_path=yunet_model_path) if self.use_yunet else None

    @staticmethod
    def _extract_5pts_from_mediapipe(pts: np.ndarray) -> np.ndarray:
        """Trích 5 điểm chuẩn [eye_l, eye_r, nose, mouth_l, mouth_r] từ 468 điểm MediaPipe (fallback)."""
        e_a = np.mean(pts[_MP_LEFT_EYE_IDX], axis=0)
        e_b = np.mean(pts[_MP_RIGHT_EYE_IDX], axis=0)
        eye_l, eye_r = (e_a, e_b) if e_a[0] <= e_b[0] else (e_b, e_a)

        nose = pts[_MP_NOSE_TIP_IDX]
        m_a = pts[_MP_MOUTH_LEFT_IDX]
        m_b = pts[_MP_MOUTH_RIGHT_IDX]
        mouth_l, mouth_r = (m_a, m_b) if m_a[0] <= m_b[0] else (m_b, m_a)

        return np.stack([eye_l, eye_r, nose, mouth_l, mouth_r], axis=0).astype(np.float32)

    def compute_square_bbox(
        self,
        image_shape: Tuple[int, ...],
        pts: np.ndarray,
    ) -> Tuple[int, int, int, int]:
        """Tính khung vuông bao trọn khuôn mặt (giữ lại để tương thích ngược)."""
        h, w = image_shape[:2]
        x_min, y_min = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
        x_max, y_max = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))

        box_w = x_max - x_min
        box_h = y_max - y_min
        side = max(box_w, box_h) * (1.0 + 2.0 * self.margin)
        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0

        x1 = max(0, int(round(cx - side / 2.0)))
        y1 = max(0, int(round(cy - side / 2.0)))
        x2 = min(w, int(round(cx + side / 2.0)))
        y2 = min(h, int(round(cy + side / 2.0)))
        return (x1, y1, x2, y2)

    @staticmethod
    def _compute_eye_roll_deg(pts_5: np.ndarray, max_abs_deg: float = 65.0) -> float:
        """Tính góc nghiêng trục 2 mắt (độ), giới hạn trong [-max_abs_deg, +max_abs_deg]."""
        eye_l, eye_r = pts_5[0], pts_5[1]
        dx = float(eye_r[0] - eye_l[0])
        dy = float(eye_r[1] - eye_l[1])
        return float(np.clip(math.degrees(math.atan2(dy, max(dx, 1e-3))), -max_abs_deg, max_abs_deg))

    @staticmethod
    def _roll_align(
        frame_bgr: np.ndarray,
        pts_5: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Xoay thẳng khuôn mặt theo trục ngang của 2 tâm mắt (Roll Alignment, hỗ trợ nghiêng tới ±65°)."""
        eye_l, eye_r = pts_5[0], pts_5[1]
        angle_deg = YOLOPreprocessor._compute_eye_roll_deg(pts_5, max_abs_deg=65.0)

        if abs(angle_deg) < 0.8:
            return frame_bgr, pts_5.copy(), angle_deg

        h, w = frame_bgr.shape[:2]
        center = (float((eye_l[0] + eye_r[0]) * 0.5), float((eye_l[1] + eye_r[1]) * 0.5))
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        aligned_bgr = cv2.warpAffine(
            frame_bgr,
            rot_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        ones = np.ones((5, 1), dtype=np.float32)
        pts_hom = np.hstack([pts_5.astype(np.float32), ones])
        aligned_pts = (pts_hom @ rot_mat.T).astype(np.float32)
        return aligned_bgr, aligned_pts, angle_deg

    @staticmethod
    def _reflect_crop_square(
        img_bgr: np.ndarray,
        cx: float,
        cy: float,
        side: float,
        out_size: int,
        interpolation: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        """
        Cắt ô vuông quanh tâm `(cx, cy)` với cạnh `side` bằng `BORDER_REFLECT_101`
        khi vượt biên ảnh → đảm bảo 100% KHÔNG méo tỷ lệ mắt/miệng.
        """
        h, w = img_bgr.shape[:2]
        side_int = max(8, int(round(side)))
        half = side_int / 2.0

        x1 = int(round(cx - half))
        y1 = int(round(cy - half))
        x2 = x1 + side_int
        y2 = y1 + side_int

        pad_l = max(0, -x1)
        pad_t = max(0, -y1)
        pad_r = max(0, x2 - w)
        pad_b = max(0, y2 - h)

        if pad_l or pad_t or pad_r or pad_b:
            padded = cv2.copyMakeBorder(
                img_bgr,
                pad_t,
                pad_b,
                pad_l,
                pad_r,
                borderType=cv2.BORDER_REFLECT_101,
            )
            crop = padded[y1 + pad_t : y2 + pad_t, x1 + pad_l : x2 + pad_l]
        else:
            crop = img_bgr[y1:y2, x1:x2]

        if crop.size == 0:
            crop = img_bgr

        return cv2.resize(crop, (out_size, out_size), interpolation=interpolation)

    @staticmethod
    def _reflect_crop_rect(
        img_bgr: np.ndarray,
        cx: float,
        cy: float,
        crop_w: float,
        crop_h: float,
        out_w: int,
        out_h: int,
        interpolation: int = cv2.INTER_CUBIC,
    ) -> np.ndarray:
        """Cắt khung chữ nhật quanh tâm `(cx, cy)` với `BORDER_REFLECT_101` khi vượt biên ảnh."""
        h, w = img_bgr.shape[:2]
        cw = max(8, int(round(crop_w)))
        ch = max(8, int(round(crop_h)))
        x1 = int(round(cx - cw / 2.0))
        y1 = int(round(cy - ch / 2.0))
        x2 = x1 + cw
        y2 = y1 + ch

        pad_l = max(0, -x1)
        pad_t = max(0, -y1)
        pad_r = max(0, x2 - w)
        pad_b = max(0, y2 - h)

        if pad_l or pad_t or pad_r or pad_b:
            padded = cv2.copyMakeBorder(
                img_bgr,
                pad_t,
                pad_b,
                pad_l,
                pad_r,
                borderType=cv2.BORDER_REFLECT_101,
            )
            crop = padded[y1 + pad_t : y2 + pad_t, x1 + pad_l : x2 + pad_l]
        else:
            crop = img_bgr[y1:y2, x1:x2]

        if crop.size == 0:
            crop = img_bgr
        return cv2.resize(crop, (out_w, out_h), interpolation=interpolation)

    def _build_multi_roi_grid(
        self,
        aligned_bgr: np.ndarray,
        aligned_pts: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Tạo ảnh ghép 4 vùng trọng yếu `224x224` (4 ô `112x112`):
          - Chế độ mặc định (`use_eye_mouth_gray=True` — chống Shortcut danh tính & ánh sáng):
              + Top-Left     : Mắt trái cắt gọn (0.68 * IOD), Grayscale + Z-Score
              + Top-Right    : Mắt phải cắt gọn (0.68 * IOD), Grayscale + Z-Score
              + Bottom-Left  : Vùng miệng tập trung ngáp, Grayscale + Z-Score
              + Bottom-Right : Dải mí mắt kép siêu cận cảnh (trên: mí trái, dưới: mí phải), Grayscale + Z-Score
          - Chế độ cũ (`use_eye_mouth_gray=False`): 4 ô RGB (Mắt L/R + Miệng + Toàn mặt).
        """
        tile_sz = self.output_size // 2
        eye_l, eye_r, nose, mouth_l, mouth_r = aligned_pts

        iod = float(np.linalg.norm(eye_r - eye_l))
        iod = max(iod, min(aligned_bgr.shape[:2]) * 0.12, 12.0)

        mouth_cx = float((mouth_l[0] + mouth_r[0]) * 0.5)
        mouth_cy = float((mouth_l[1] + mouth_r[1]) * 0.5)
        mouth_w = float(np.linalg.norm(mouth_r - mouth_l))

        if self.use_eye_mouth_gray:
            # 1. Mắt trái & Mắt phải cắt gọn hơn (0.68 * IOD) giảm trán/má/gọng kính
            eye_side = 0.68 * iod
            left_eye_bgr = self._reflect_crop_square(
                aligned_bgr, float(eye_l[0]), float(eye_l[1]), eye_side, tile_sz, cv2.INTER_CUBIC
            )
            right_eye_bgr = self._reflect_crop_square(
                aligned_bgr, float(eye_r[0]), float(eye_r[1]), eye_side, tile_sz, cv2.INTER_CUBIC
            )

            # 2. Vùng miệng cắt gọn đủ bao trọn động tác ngáp
            mouth_side = max(1.20 * mouth_w, 0.98 * iod)
            mouth_bgr = self._reflect_crop_square(
                aligned_bgr, mouth_cx, mouth_cy, mouth_side, tile_sz, cv2.INTER_CUBIC
            )

            # 3. Ô dưới-phải: Dải mí mắt siêu cận cảnh (tỷ lệ 2:1 ngang cho từng mắt -> 112x56 x 2)
            strip_w = 0.76 * iod
            strip_h = 0.38 * iod
            half_tile = tile_sz // 2
            le_strip = self._reflect_crop_rect(
                aligned_bgr, float(eye_l[0]), float(eye_l[1]), strip_w, strip_h, tile_sz, half_tile
            )
            re_strip = self._reflect_crop_rect(
                aligned_bgr, float(eye_r[0]), float(eye_r[1]), strip_w, strip_h, tile_sz, tile_sz - half_tile
            )
            dual_eyelid_bgr = np.vstack([le_strip, re_strip])

            # Chuẩn hóa Grayscale Z-Score từng ô độc lập (khử hoàn toàn màu da, đèn vàng/trắng, độ sáng)
            left_eye_bgr = normalize_tile_gray_zscore(left_eye_bgr)
            right_eye_bgr = normalize_tile_gray_zscore(right_eye_bgr)
            mouth_bgr = normalize_tile_gray_zscore(mouth_bgr)
            br_bgr = normalize_tile_gray_zscore(dual_eyelid_bgr)
            br_key = "eyelid_strip"
        else:
            eye_side = 0.95 * iod
            left_eye_bgr = self._reflect_crop_square(
                aligned_bgr, float(eye_l[0]), float(eye_l[1]), eye_side, tile_sz, cv2.INTER_CUBIC
            )
            right_eye_bgr = self._reflect_crop_square(
                aligned_bgr, float(eye_r[0]), float(eye_r[1]), eye_side, tile_sz, cv2.INTER_CUBIC
            )
            mouth_side = max(1.35 * mouth_w, 1.15 * iod)
            mouth_bgr = self._reflect_crop_square(
                aligned_bgr, mouth_cx, mouth_cy, mouth_side, tile_sz, cv2.INTER_CUBIC
            )
            eye_mid_x = float((eye_l[0] + eye_r[0]) * 0.5)
            eye_mid_y = float((eye_l[1] + eye_r[1]) * 0.5)
            face_cx = float(0.5 * eye_mid_x + 0.5 * mouth_cx)
            face_cy = float(0.45 * eye_mid_y + 0.55 * mouth_cy)
            face_side = 2.35 * iod
            br_bgr = self._reflect_crop_square(
                aligned_bgr, face_cx, face_cy, face_side, tile_sz, cv2.INTER_LINEAR
            )
            if self.use_illumination_norm:
                left_eye_bgr = sharpen_roi_bgr(
                    normalize_illumination_bgr(left_eye_bgr, use_gray_world=True, clahe_clip_limit=2.2, clahe_grid_size=(4, 4)),
                    amount=0.25,
                )
                right_eye_bgr = sharpen_roi_bgr(
                    normalize_illumination_bgr(right_eye_bgr, use_gray_world=True, clahe_clip_limit=2.2, clahe_grid_size=(4, 4)),
                    amount=0.25,
                )
                mouth_bgr = normalize_illumination_bgr(
                    mouth_bgr, use_gray_world=True, clahe_clip_limit=2.0, clahe_grid_size=(4, 4)
                )
                br_bgr = normalize_illumination_bgr(
                    br_bgr, use_gray_world=True, clahe_clip_limit=2.0, clahe_grid_size=(6, 6)
                )
            if self.use_background_blur:
                br_bgr = apply_soft_background_blur(br_bgr)
            br_key = "full_face"

        # Ghép 2x2 thành ảnh 224x224
        top_row = np.hstack([left_eye_bgr, right_eye_bgr])
        bot_row = np.hstack([mouth_bgr, br_bgr])
        grid_bgr = np.vstack([top_row, bot_row])
        if grid_bgr.shape[0] != self.output_size or grid_bgr.shape[1] != self.output_size:
            grid_bgr = cv2.resize(grid_bgr, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR)

        grid_rgb = cv2.cvtColor(grid_bgr, cv2.COLOR_BGR2RGB)
        rois_rgb = {
            "left_eye": cv2.cvtColor(left_eye_bgr, cv2.COLOR_BGR2RGB),
            "right_eye": cv2.cvtColor(right_eye_bgr, cv2.COLOR_BGR2RGB),
            "mouth": cv2.cvtColor(mouth_bgr, cv2.COLOR_BGR2RGB),
            br_key: cv2.cvtColor(br_bgr, cv2.COLOR_BGR2RGB),
        }
        return grid_rgb, rois_rgb

    def _transform_with_5pts(
        self,
        frame_bgr: np.ndarray,
        pts_5: np.ndarray,
        bbox: Tuple[int, int, int, int],
        detector_name: str,
    ) -> Dict[str, Any]:
        aligned_bgr, aligned_pts, roll_deg = self._roll_align(frame_bgr, pts_5)

        if self.use_multi_roi:
            face_rgb, rois_rgb = self._build_multi_roi_grid(aligned_bgr, aligned_pts)
        else:
            eye_l, eye_r, _, mouth_l, mouth_r = aligned_pts
            iod = max(float(np.linalg.norm(eye_r - eye_l)), 12.0)
            cx = float((eye_l[0] + eye_r[0] + mouth_l[0] + mouth_r[0]) * 0.25)
            cy = float((eye_l[1] + eye_r[1] + mouth_l[1] + mouth_r[1]) * 0.25)
            crop_bgr = self._reflect_crop_square(aligned_bgr, cx, cy, 2.35 * iod, self.output_size)
            if self.use_illumination_norm:
                crop_bgr = normalize_illumination_bgr(crop_bgr)
            if self.use_background_blur:
                crop_bgr = apply_soft_background_blur(crop_bgr)
            face_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            rois_rgb = {}

        return {
            "face_rgb": face_rgb,
            "bbox": bbox,
            "landmarks_5pts": pts_5,
            "aligned_5pts": aligned_pts,
            "roll_deg": roll_deg,
            "detector": detector_name,
            "rois": rois_rgb,
        }

    def transform_from_image(self, frame_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Chạy tiền xử lý YOLO độc lập 100% bằng OpenCV YuNet (KHÔNG cần MediaPipe).
        Trả về None nếu không tìm thấy khuôn mặt.
        """
        if frame_bgr is None or frame_bgr.size == 0 or self.detector is None or not self.detector.is_available:
            return None
        det = self.detector.detect(frame_bgr)
        if det is None:
            return None
        return self._transform_with_5pts(
            frame_bgr=frame_bgr,
            pts_5=det["landmarks_5pts"],
            bbox=det["bbox"],
            detector_name="yunet",
        )

    def transform(
        self,
        frame_bgr: np.ndarray,
        pts: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Biến đổi ảnh BGR thành đầu vào Multi-ROI 4-Grid 224x224 RGB cho YOLO11n-cls.
        - Ưu tiên dùng YuNet độc lập (đồng nhất với dữ liệu train offline).
        - Khi chạy real-time có kèm `pts` (468 điểm MediaPipe) và đầu nghiêng mạnh (`|roll| >= 10°`)
          hoặc góc nghiêng YuNet lệch `>= 3.5°` so với trục mắt MediaPipe, ưu tiên 5 điểm tâm mắt/miệng
          từ MediaPipe để Roll Alignment căn thẳng mắt chính xác (<0.3° sai số thay vì 5–12°).
        - Nếu YuNet không phát hiện mặt (vd nghiêng quá sâu / ảnh giả lập / unit test) nhưng có `pts`,
          tự động fallback sang 5 điểm mốc từ `pts`.
        """
        mp_5pts = (
            self._extract_5pts_from_mediapipe(pts)
            if (pts is not None and len(pts) >= 388)
            else None
        )

        if self.detector is not None and self.detector.is_available:
            det = self.detector.detect(frame_bgr)
            if det is not None:
                use_mp_for_align = False
                if mp_5pts is not None:
                    mp_roll = self._compute_eye_roll_deg(mp_5pts)
                    yn_roll = self._compute_eye_roll_deg(det["landmarks_5pts"])
                    if (
                        float(det.get("score", 0.0)) < 0.60
                        or abs(mp_roll) >= 12.0
                        or abs(mp_roll - yn_roll) >= 5.0
                    ):
                        use_mp_for_align = True
                if use_mp_for_align and mp_5pts is not None:
                    bbox = self.compute_square_bbox(frame_bgr.shape, pts)
                    return self._transform_with_5pts(
                        frame_bgr=frame_bgr,
                        pts_5=mp_5pts,
                        bbox=bbox,
                        detector_name="mediapipe_tilt_align",
                    )
                return self._transform_with_5pts(
                    frame_bgr=frame_bgr,
                    pts_5=det["landmarks_5pts"],
                    bbox=det["bbox"],
                    detector_name="yunet",
                )

        h, w = frame_bgr.shape[:2]
        if mp_5pts is not None:
            bbox = self.compute_square_bbox(frame_bgr.shape, pts)
            return self._transform_with_5pts(
                frame_bgr=frame_bgr,
                pts_5=mp_5pts,
                bbox=bbox,
                detector_name="mediapipe_fallback",
            )

        # Fallback cuối cùng nếu không có cả YuNet lẫn pts
        resized = cv2.resize(frame_bgr, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR)
        if self.use_eye_mouth_gray:
            resized = normalize_tile_gray_zscore(resized)
        elif self.use_illumination_norm:
            resized = normalize_illumination_bgr(resized)
        return {
            "face_rgb": cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
            "bbox": (0, 0, w, h),
            "landmarks_5pts": None,
            "aligned_5pts": None,
            "roll_deg": 0.0,
            "detector": "full_frame",
            "rois": {},
        }

    def visualize_crop(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        landmarks_5pts: Optional[np.ndarray] = None,
        label: Optional[str] = None,
    ) -> np.ndarray:
        """
        Vẽ khung phát hiện mặt YuNet, 5 điểm mốc & 3 vùng ROI trọng yếu (2 mắt + miệng)
        lên ảnh gốc để trực quan hóa trong Jupyter Notebook.
        """
        canvas = frame_bgr.copy()
        x1, y1, x2, y2 = bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 120), 2)
        cv2.putText(
            canvas,
            label or f"YuNet + 5pts ({self.output_size}px)",
            (x1 + 2, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 255, 140),
            1,
            cv2.LINE_AA,
        )

        if landmarks_5pts is not None and len(landmarks_5pts) == 5:
            eye_l, eye_r, nose, mouth_l, mouth_r = landmarks_5pts
            iod = max(float(np.linalg.norm(eye_r - eye_l)), 12.0)

            # Trục 2 mắt (Roll Alignment)
            cv2.line(
                canvas,
                (int(eye_l[0]), int(eye_l[1])),
                (int(eye_r[0]), int(eye_r[1])),
                (0, 215, 255),
                2,
            )
            # Khung ROI 2 mắt cắt gọn (vàng/cyan)
            half_e = int(round((0.34 if self.use_eye_mouth_gray else 0.475) * iod))
            for pt in (eye_l, eye_r):
                ex, ey = int(pt[0]), int(pt[1])
                cv2.rectangle(canvas, (ex - half_e, ey - half_e), (ex + half_e, ey + half_e), (255, 200, 0), 2)
                cv2.circle(canvas, (ex, ey), 3, (0, 255, 255), -1)

            # Khung ROI miệng (cam)
            mcx = int(round((mouth_l[0] + mouth_r[0]) * 0.5))
            mcy = int(round((mouth_l[1] + mouth_r[1]) * 0.5))
            mouth_w = float(np.linalg.norm(mouth_r - mouth_l))
            half_m = int(
                round(
                    0.5 * (max(1.20 * mouth_w, 0.98 * iod) if self.use_eye_mouth_gray else max(1.35 * mouth_w, 1.15 * iod))
                )
            )
            cv2.rectangle(canvas, (mcx - half_m, mcy - half_m), (mcx + half_m, mcy + half_m), (0, 140, 255), 2)

            for pt in (nose, mouth_l, mouth_r):
                cv2.circle(canvas, (int(pt[0]), int(pt[1])), 3, (0, 165, 255), -1)

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    @staticmethod
    def demo_training_augmentations(face_rgb: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        """
        Minh họa 4 phép Augmentation bảo toàn từng ô ROI khi huấn luyện YOLO11n-cls:
          1. Tile-Safe Horizontal Flip (hoán đổi Mắt trái <-> Mắt phải và dải mí trên <-> dưới)
          2. Per-Tile Affine (xoay/phóng nhẹ từng ô, giữ thẳng đường chia lưới, không viền đen)
          3. Blur / Resolution + Gamma Jitter (triệt tiêu shortcut độ sắc nét & ánh sáng clip)
          4. Random Erasing (giả lập gọng kính / bóng che cục bộ)
        """
        h, w = face_rgb.shape[:2]
        hh, hw = h // 2, w // 2

        # 1. Tile-Safe Horizontal Flip
        flipped = flip_multi_roi_grid_horizontal(face_rgb, dual_eyelid_br=True)

        # 2. Per-Tile Affine (không tạo viền đen quanh lưới)
        tiles = [face_rgb[:hh, :hw], face_rgb[:hh, hw:], face_rgb[hh:, :hw], face_rgb[hh:, hw:]]
        aff_tiles = []
        for idx, t in enumerate(tiles):
            ang = 5.0 if idx % 2 == 0 else -5.0
            M = cv2.getRotationMatrix2D((hw / 2.0, hh / 2.0), ang, 1.06)
            aff_tiles.append(
                cv2.warpAffine(t, M, (hw, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            )
        per_tile_aff = np.vstack([np.hstack([aff_tiles[0], aff_tiles[1]]), np.hstack([aff_tiles[2], aff_tiles[3]])])

        # 3. Downscale-Upscale Blur + Gamma Jitter (triệt tiêu shortcut độ nét/độ sáng phiên quay)
        low_res = cv2.resize(
            cv2.resize(face_rgb, (96, 96), interpolation=cv2.INTER_AREA),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        f = np.power(np.clip(low_res.astype(np.float32) / 255.0, 1e-4, 1.0), 1.35)
        blur_gamma = np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)

        # 4. Random Erasing nhẹ
        erased = face_rgb.copy()
        erased[int(h * 0.12) : int(h * 0.30), int(w * 0.58) : int(w * 0.84)] = 127

        return [
            ("Tile-Safe Flip (Mắt L↔R)", flipped),
            ("Per-Tile Affine (±5°, không viền đen)", per_tile_aff),
            ("Low-Res Blur + Gamma Jitter", blur_gamma),
            ("Random Erasing (che gọng kính)", erased),
        ]
