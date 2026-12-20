"""
Tầng dịch vụ suy luận (Model Service) cho Project 1 — Backend REST API.

Trách nhiệm:
1. Nạp nóng (Plug-and-Play) và quản lý an toàn 3 mô hình trong `saved_models/`:
   - xgb    -> saved_models/member1_xgb.joblib (Tabular EAR/MAR/Head Pose)
   - yolo   -> saved_models/member2_yolo.pt    (RGB Face 224x224)
   - ddamfn -> saved_models/member3_ddamfn.pt  (Aligned Face 112x112)
2. Tiền xử lý ảnh đầu vào bằng `src.preprocessing.FaceProcessor` (MediaPipe Face Mesh)
   với khóa luồng (thread-safe) cho REST API đồng thời.
3. Cung cấp hàm suy luận chuẩn cho:
   - Ảnh upload (bytes / base64)
   - Vector đặc trưng 7 chiều dạng bảng (Tabular JSON)
   - So sánh đồng thời cả 3 mô hình trên cùng 1 mẫu ảnh
   - Đọc báo cáo đánh giá từ thư mục `reports/*.json`
"""

from __future__ import annotations

import base64
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Type

import cv2
import numpy as np

from backend.schemas import (
    ComparePredictionResponse,
    FaceMetrics,
    FeatureSampleRequest,
    ModelCatalogResponse,
    ModelStatusItem,
    PredictionResponse,
    PreprocessingVizItem,
    ReportsResponse,
    ReportSummaryItem,
    SingleModelCompareItem,
)
from src.config import (
    CLASS_DISPLAY_NAMES,
    DEFAULT_ALERT_SECONDS,
    DROWSY_PROB_THRESHOLD,
    MAR_YAWN_THRESHOLD,
    MEMBER1_MODEL_PATH,
    MEMBER2_MODEL_PATH,
    MEMBER3_MODEL_PATH,
    REPORT_DIR,
)
from src.models.base_model import BaseDrowsinessModel
from src.models.ddamfn_wrapper import DDAMFNWrapper
from src.models.xgb_wrapper import XGBDrowsinessWrapper
from src.models.yolo_wrapper import YOLODrowsinessWrapper
from src.preprocessing import (
    DDAMFNPreprocessor,
    FaceProcessor,
    TabularPreprocessor,
    YOLOPreprocessor,
)

logger = logging.getLogger("drowsiness_api")

MODEL_SPECS: List[Dict[str, Any]] = [
    {
        "id": "xgb",
        "label": "XGBoost (TV1 — Tabular EAR/MAR/Pose)",
        "short_name": "XGBoost",
        "input_type": "7 geometric features (EAR, MAR, Pitch, Yaw, Roll)",
        "path": MEMBER1_MODEL_PATH,
        "wrapper_cls": XGBDrowsinessWrapper,
    },
    {
        "id": "yolo",
        "label": "YOLO11n-cls (TV2 — RGB Face 224x224)",
        "short_name": "YOLO11n-cls",
        "input_type": "RGB cropped face image (224x224)",
        "path": MEMBER2_MODEL_PATH,
        "wrapper_cls": YOLODrowsinessWrapper,
    },
    {
        "id": "ddamfn",
        "label": "DDAMFN (TV3 — Aligned Face 112x112)",
        "short_name": "DDAMFN",
        "input_type": "5-point affine aligned face image (112x112)",
        "path": MEMBER3_MODEL_PATH,
        "wrapper_cls": DDAMFNWrapper,
    },
]


def decode_image_bytes(img_bytes: bytes) -> Optional[np.ndarray]:
    """Giải mã mảng byte ảnh (JPEG/PNG/WEBP/BMP) thành mảng numpy BGR."""
    if not img_bytes:
        return None
    try:
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


MAX_IMAGE_BYTES = 10 * 1024 * 1024  # Giới hạn 10 MB / ảnh mẫu


def is_base64_oversized(data_url: str, max_bytes: int = MAX_IMAGE_BYTES) -> bool:
    """Kiểm tra nhanh kích thước chuỗi Base64 trước khi giải mã để chống tấn công bộ nhớ."""
    if not data_url:
        return False
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    max_b64_chars = int(math.ceil(max_bytes * 4.0 / 3.0)) + 16
    return len(encoded) > max_b64_chars


def decode_base64_image(data_url: str, max_bytes: int = MAX_IMAGE_BYTES) -> Optional[np.ndarray]:
    """Giải mã chuỗi ảnh Base64 hoặc Data URL thành mảng numpy BGR (có kiểm tra giới hạn dung lượng)."""
    if not data_url or is_base64_oversized(data_url, max_bytes=max_bytes):
        return None
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        img_bytes = base64.b64decode(encoded, validate=False)
        if len(img_bytes) > max_bytes:
            return None
        return decode_image_bytes(img_bytes)
    except Exception:
        return None


def _describe_eye_state(ear: float) -> str:
    if ear <= 0.0:
        return "Unknown"
    if ear < 0.21:
        return "Eyes Closed"
    if ear < 0.25:
        return "Half-Closed / Heavy"
    return "Eyes Open"


def _heuristic_drowsy_prob(ear_avg: float, mar: float, pitch: float) -> float:
    """
    Hàm ước lượng xác suất buồn ngủ dựa trên quy tắc sinh trắc học (EAR / MAR / Head Pitch).
    CHỈ sử dụng khi người dùng bật `allow_heuristic_fallback=True` và chưa có file trọng số
    ML trong `saved_models/`, giúp kiểm thử API & UI Demo ngay cả trước khi huấn luyện xong.
    """
    # EAR thấp (< 0.23) làm tăng mạnh xác suất buồn ngủ
    ear_score = 1.0 / (1.0 + math.exp(22.0 * (ear_avg - 0.225)))
    # MAR viền môi trong cao (>= MAR_YAWN_THRESHOLD = 0.20) biểu hiện ngáp
    mar_score = 1.0 / (1.0 + math.exp(-22.0 * (mar - MAR_YAWN_THRESHOLD)))
    # Gục đầu xuống (|Pitch| > 22 độ)
    pitch_score = 1.0 / (1.0 + math.exp(-0.18 * (abs(pitch) - 22.0)))

    combined = 0.65 * ear_score + 0.25 * mar_score + 0.10 * pitch_score
    return float(np.clip(combined, 0.01, 0.99))


def _encode_rgb_data_url(
    img_rgb: Optional[np.ndarray],
    ext: str = ".png",
    jpeg_quality: int = 88,
) -> Optional[str]:
    """Mã hóa mảng ảnh RGB uint8 thành Data URL base64 (PNG lossless hoặc JPEG nhẹ)."""
    if img_rgb is None or not isinstance(img_rgb, np.ndarray) or img_rgb.size == 0:
        return None
    try:
        bgr = cv2.cvtColor(np.asarray(img_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext == ".jpg" else []
        ok, buf = cv2.imencode(ext, bgr, params)
        if not ok:
            return None
        mime = "image/jpeg" if ext == ".jpg" else "image/png"
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception:
        return None


def _scale_frame_for_viz(frame_bgr: np.ndarray, max_side: int = 720) -> tuple[np.ndarray, float]:
    """Thu nhỏ ảnh về tối đa `max_side` để nét vẽ landmarks/ROI rõ đều và payload nhẹ."""
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side or longest <= 0:
        return frame_bgr, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(
        frame_bgr,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _scale_bbox(bbox: Optional[tuple], scale: float, shape: tuple) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    if bbox is None:
        return (0, 0, w, h)
    x1, y1, x2, y2 = bbox
    return (
        max(0, int(round(x1 * scale))),
        max(0, int(round(y1 * scale))),
        min(w, int(round(x2 * scale))),
        min(h, int(round(y2 * scale))),
    )


def build_preprocessing_viz(
    model_id: str,
    processed: Dict[str, Any],
    fallback_frame_bgr: Optional[np.ndarray] = None,
) -> Optional[PreprocessingVizItem]:
    """
    Tạo ảnh minh họa cách từng mô hình quét khuôn mặt và dữ liệu đầu vào thực tế
    để phục vụ học tập & thuyết trình trên Tab Phân tích ảnh.
    """
    if not processed.get("face_detected"):
        return None

    raw_bgr = processed.get("work_bgr")
    if raw_bgr is None:
        raw_bgr = fallback_frame_bgr

    viz_bgr: Optional[np.ndarray] = None
    scale = 1.0
    if raw_bgr is not None and isinstance(raw_bgr, np.ndarray) and raw_bgr.size > 0:
        viz_bgr, scale = _scale_frame_for_viz(raw_bgr, max_side=720)

    if model_id == "xgb":
        scan_url = None
        pts = processed.get("landmarks_468")
        if viz_bgr is not None and pts is not None:
            tab_prep = TabularPreprocessor()
            scan_rgb = tab_prep.visualize(viz_bgr, np.asarray(pts, dtype=np.float32) * scale)
            scan_url = _encode_rgb_data_url(scan_rgb, ext=".jpg", jpeg_quality=88)
        return PreprocessingVizItem(
            model_id="xgb",
            title="XGBoost — 468 Landmarks & 7 đặc trưng hình học",
            scan_image=scan_url,
            scan_caption="Đa giác mắt (EAR xanh lá), đường đo miệng (MAR cam) & 6 điểm góc đầu PnP (xanh dương).",
            model_input_image=None,
            model_input_caption="XGBoost không đọc pixel ảnh — mô hình nhận trực tiếp vector 7 số bên dưới.",
            extra_info=(
                f"Yaw {float(processed.get('yaw', 0.0)):.1f}° · "
                f"Pitch {float(processed.get('pitch', 0.0)):.1f}° · "
                f"Roll {float(processed.get('roll', 0.0)):.1f}°"
            ),
        )

    if model_id == "yolo":
        scan_url = None
        detector = str(processed.get("yolo_detector", "yunet"))
        roll_deg = float(processed.get("yolo_roll_deg", 0.0))
        det_label_map = {
            "yunet": "YuNet + 5pts",
            "mediapipe_tilt_align": "MediaPipe Tilt-Align + 5pts",
            "mediapipe_fallback": "MediaPipe Fallback + 5pts",
            "full_frame": "Full Frame",
        }
        det_label = det_label_map.get(detector, detector)
        if viz_bgr is not None:
            yolo_prep = YOLOPreprocessor(use_yunet=False)
            bbox_s = _scale_bbox(processed.get("bbox"), scale, viz_bgr.shape)
            yn_pts = processed.get("yolo_landmarks_5pts")
            yn_pts_s = np.asarray(yn_pts, dtype=np.float32) * scale if yn_pts is not None else None
            scan_rgb = yolo_prep.visualize_crop(viz_bgr, bbox_s, yn_pts_s, label=det_label)
            scan_url = _encode_rgb_data_url(scan_rgb, ext=".jpg", jpeg_quality=88)

        input_url = _encode_rgb_data_url(processed.get("face_rgb"), ext=".png")
        return PreprocessingVizItem(
            model_id="yolo",
            title="YOLO11n-cls — Eye-Mouth Grayscale 4-Grid (224×224)",
            scan_image=scan_url,
            scan_caption=f"Phát hiện mặt & 3 vùng ROI (2 mắt + miệng) bằng {det_label}.",
            model_input_image=input_url,
            model_input_caption="Ảnh xám chuẩn hóa Z-Score 224×224 thực tế đưa vào mạng YOLO11n-cls.",
            extra_info=f"Bộ dò: {det_label} · Roll Align: {roll_deg:+.1f}°",
        )

    if model_id == "ddamfn":
        scan_url = None
        pts5 = processed.get("landmarks_5pts")
        if viz_bgr is not None and pts5 is not None:
            ddamfn_prep = DDAMFNPreprocessor()
            scan_rgb = ddamfn_prep.visualize_5pts(viz_bgr, np.asarray(pts5, dtype=np.float32) * scale)
            scan_url = _encode_rgb_data_url(scan_rgb, ext=".jpg", jpeg_quality=88)

        input_url = _encode_rgb_data_url(processed.get("aligned_face"), ext=".png")
        return PreprocessingVizItem(
            model_id="ddamfn",
            title="DDAMFN — Căn chỉnh ArcFace 5 điểm (112×112 RGB)",
            scan_image=scan_url,
            scan_caption="5 điểm mốc MediaPipe (2 tâm mắt, mũi, 2 khóe miệng) & trục nối 2 mắt.",
            model_input_image=input_url,
            model_input_caption="Khuôn mặt đã xoay phẳng bằng Similarity Affine (112×112 RGB) đưa vào DDAMFN.",
            extra_info=(
                f"Yaw {float(processed.get('yaw', 0.0)):.1f}° · "
                f"Pitch {float(processed.get('pitch', 0.0)):.1f}° · "
                f"Roll {float(processed.get('roll', 0.0)):.1f}°"
            ),
        )

    return None


def _build_metrics(processed: Dict[str, Any], frame_shape: Optional[tuple] = None) -> FaceMetrics:
    norm_bbox: Optional[List[float]] = None
    if processed.get("bbox") is not None and frame_shape is not None:
        img_h, img_w = frame_shape[:2]
        x1, y1, x2, y2 = processed["bbox"]
        norm_bbox = [
            round(x1 / img_w, 4),
            round(y1 / img_h, 4),
            round(x2 / img_w, 4),
            round(y2 / img_h, 4),
        ]

    ear_avg = float(processed.get("ear", 0.0))
    mar = float(processed.get("mar", 0.0))
    return FaceMetrics(
        ear_left=round(float(processed.get("ear_left", 0.0)), 4),
        ear_right=round(float(processed.get("ear_right", 0.0)), 4),
        ear_avg=round(ear_avg, 4),
        mar=round(mar, 4),
        pitch=round(float(processed.get("pitch", 0.0)), 2),
        yaw=round(float(processed.get("yaw", 0.0)), 2),
        roll=round(float(processed.get("roll", 0.0)), 2),
        bbox=norm_bbox,
        eye_state=_describe_eye_state(ear_avg),
        yawn_detected=mar >= MAR_YAWN_THRESHOLD,
    )


class DrowsinessModelService:
    """Dịch vụ quản lý vòng đời mô hình và thực thi suy luận cho Backend REST API."""

    def __init__(self) -> None:
        self.models: Dict[str, BaseDrowsinessModel] = {}
        self.statuses: Dict[str, ModelStatusItem] = {}
        self.default_model_id: Optional[str] = None
        self._static_face_processor: Optional[FaceProcessor] = None
        self._face_lock = threading.Lock()
        self._reload_lock = threading.Lock()

    def startup(self) -> None:
        """Khởi tạo khi FastAPI lifespan bắt đầu."""
        self.scan_and_load()
        try:
            self._static_face_processor = FaceProcessor(
                static_image_mode=True,
                min_detection_confidence=0.4,
            )
            logger.info("Đã khởi tạo MediaPipe FaceProcessor (static_image_mode=True).")
        except Exception as exc:
            self._static_face_processor = None
            logger.error("Không thể khởi tạo MediaPipe FaceProcessor: %s", exc)

    def shutdown(self) -> None:
        """Giải phóng tài nguyên khi FastAPI tắt."""
        if self._static_face_processor is not None:
            self._static_face_processor.close()
            self._static_face_processor = None

    @property
    def face_processor_ready(self) -> bool:
        return self._static_face_processor is not None

    def scan_and_load(self) -> ModelCatalogResponse:
        """
        Quét thư mục saved_models/ và nạp an toàn các mô hình có sẵn bằng cơ chế
        atomic dict swap — đảm bảo không bao giờ làm trống state khi đang có request đồng thời.
        """
        with self._reload_lock:
            new_models: Dict[str, BaseDrowsinessModel] = {}
            new_statuses: Dict[str, ModelStatusItem] = {}
            new_default_id: Optional[str] = None

            for spec in MODEL_SPECS:
                model_id: str = spec["id"]
                model_path: Path = spec["path"]
                wrapper_cls: Type[BaseDrowsinessModel] = spec["wrapper_cls"]

                if not model_path.exists():
                    new_statuses[model_id] = ModelStatusItem(
                        id=model_id,
                        label=spec["label"],
                        short_name=spec["short_name"],
                        input_type=spec["input_type"],
                        file_name=model_path.name,
                        available=False,
                        status="Chưa có file model",
                    )
                    logger.info("Bỏ qua [%s]: Chưa có file %s", model_id, model_path)
                    continue

                try:
                    instance = wrapper_cls(model_path=model_path)
                    new_models[model_id] = instance
                    new_statuses[model_id] = ModelStatusItem(
                        id=model_id,
                        label=spec["label"],
                        short_name=spec["short_name"],
                        input_type=spec["input_type"],
                        file_name=model_path.name,
                        available=True,
                        status="Sẵn sàng",
                    )
                    if new_default_id is None:
                        new_default_id = model_id
                    logger.info("Đã nạp thành công mô hình [%s] từ %s", model_id, model_path)
                except Exception as exc:
                    new_statuses[model_id] = ModelStatusItem(
                        id=model_id,
                        label=spec["label"],
                        short_name=spec["short_name"],
                        input_type=spec["input_type"],
                        file_name=model_path.name,
                        available=False,
                        status=f"Lỗi nạp model ({type(exc).__name__})",
                    )
                    logger.warning("Không thể nạp mô hình [%s]: %s", model_id, exc)

            # Atomic swap: các luồng đọc snapshot cũ/mới đều nhất quán, không bao giờ gặp KeyError
            self.models = new_models
            self.statuses = new_statuses
            self.default_model_id = new_default_id

        return self.get_catalog()

    def get_catalog(self) -> ModelCatalogResponse:
        statuses = self.statuses
        return ModelCatalogResponse(
            models=[statuses[spec["id"]] for spec in MODEL_SPECS if spec["id"] in statuses],
            default_model_id=self.default_model_id,
            threshold=DROWSY_PROB_THRESHOLD,
            default_alert_seconds=DEFAULT_ALERT_SECONDS,
        )

    def resolve_model(
        self,
        requested_model_id: Optional[str],
    ) -> tuple[Optional[BaseDrowsinessModel], Optional[str], Dict[str, ModelStatusItem]]:
        """Lấy nhất quán snapshot (model, active_id, statuses) chống race condition khi reload."""
        models = self.models
        statuses = self.statuses
        default_id = self.default_model_id
        if requested_model_id and requested_model_id in models:
            return models[requested_model_id], requested_model_id, statuses
        if requested_model_id is None and default_id and default_id in models:
            return models[default_id], default_id, statuses
        return None, None, statuses

    def get_model(self, model_id: Optional[str]) -> Optional[BaseDrowsinessModel]:
        model, _, _ = self.resolve_model(model_id)
        return model

    def resolve_active_model_id(self, requested_model_id: Optional[str]) -> Optional[str]:
        _, active_id, _ = self.resolve_model(requested_model_id)
        return active_id

    def process_static_frame(
        self,
        frame_bgr: np.ndarray,
        include_work_frame: bool = False,
    ) -> Dict[str, Any]:
        if self._static_face_processor is None:
            raise RuntimeError("MediaPipe FaceProcessor chưa sẵn sàng trên server.")
        with self._face_lock:
            return self._static_face_processor.process(
                frame_bgr,
                include_work_frame=include_work_frame,
            )

    def predict_from_bgr(
        self,
        frame_bgr: np.ndarray,
        model_id: Optional[str] = None,
        threshold: float = DROWSY_PROB_THRESHOLD,
        allow_heuristic_fallback: bool = True,
        include_visualizations: bool = False,
    ) -> PredictionResponse:
        """Suy luận đầy đủ từ 1 ảnh khuôn mặt BGR và trả về JSON PredictionResponse."""
        t0 = time.perf_counter()
        processed = self.process_static_frame(frame_bgr, include_work_frame=include_visualizations)
        metrics = _build_metrics(processed, frame_bgr.shape)
        face_detected = bool(processed["face_detected"])

        active_model, active_id, statuses = self.resolve_model(model_id)
        if not face_detected:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            resolved_id = model_id or self.default_model_id
            status_obj = statuses.get(resolved_id) if resolved_id else None
            return PredictionResponse(
                face_detected=False,
                prediction_class=None,
                prediction_label="Không phát hiện khuôn mặt",
                drowsy_prob=0.0,
                alert_prob=0.0,
                confidence=0.0,
                threshold=threshold,
                model_id=resolved_id,
                model_name=status_obj.short_name if status_obj is not None else "None",
                model_ready=active_model is not None,
                inference_mode="no_face",
                latency_ms=round(latency_ms, 2),
                metrics=metrics,
                warning="Không tìm thấy khuôn mặt rõ nét trong ảnh mẫu đầu vào.",
                preprocessing_viz=None,
            )

        warning_msg: Optional[str] = None

        if active_model is not None and active_id is not None:
            drowsy_prob = float(active_model.predict_drowsy_prob(processed))
            alert_prob = float(np.clip(1.0 - drowsy_prob, 0.0, 1.0))
            pred_cls = int(drowsy_prob >= threshold)
            viz_item = (
                build_preprocessing_viz(active_id, processed, fallback_frame_bgr=frame_bgr)
                if include_visualizations
                else None
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            status_obj = statuses.get(active_id)
            return PredictionResponse(
                face_detected=True,
                prediction_class=pred_cls,
                prediction_label=CLASS_DISPLAY_NAMES[pred_cls],
                drowsy_prob=round(drowsy_prob, 4),
                alert_prob=round(alert_prob, 4),
                confidence=round(max(drowsy_prob, alert_prob), 4),
                threshold=threshold,
                model_id=active_id,
                model_name=status_obj.label if status_obj is not None else active_model.display_name,
                model_ready=True,
                inference_mode="ml_model",
                latency_ms=round(latency_ms, 2),
                metrics=metrics,
                warning=None,
                preprocessing_viz=viz_item,
            )

        requested_status = statuses.get(model_id) if model_id else None
        requested_label = (
            requested_status.file_name
            if requested_status is not None
            else "saved_models/*.joblib / *.pt"
        )
        viz_fallback_id = model_id or self.default_model_id or "xgb"
        viz_item = (
            build_preprocessing_viz(viz_fallback_id, processed, fallback_frame_bgr=frame_bgr)
            if include_visualizations
            else None
        )
        if allow_heuristic_fallback:
            drowsy_prob = _heuristic_drowsy_prob(metrics.ear_avg, metrics.mar, metrics.pitch)
            alert_prob = float(np.clip(1.0 - drowsy_prob, 0.0, 1.0))
            pred_cls = int(drowsy_prob >= threshold)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            warning_msg = (
                f"Chưa tìm thấy file trọng số ({requested_label}) trong saved_models/. "
                "Đang trả về ước lượng tạm thời từ chỉ số sinh trắc EAR/MAR/Head Pose."
            )
            return PredictionResponse(
                face_detected=True,
                prediction_class=pred_cls,
                prediction_label=CLASS_DISPLAY_NAMES[pred_cls],
                drowsy_prob=round(drowsy_prob, 4),
                alert_prob=round(alert_prob, 4),
                confidence=round(max(drowsy_prob, alert_prob), 4),
                threshold=threshold,
                model_id=model_id,
                model_name="Heuristic EAR/MAR Fallback (Chưa nạp trọng số ML)",
                model_ready=False,
                inference_mode="heuristic_ear_mar_fallback",
                latency_ms=round(latency_ms, 2),
                metrics=metrics,
                warning=warning_msg,
                preprocessing_viz=viz_item,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResponse(
            face_detected=True,
            prediction_class=None,
            prediction_label="Mô hình chưa sẵn sàng",
            drowsy_prob=0.0,
            alert_prob=0.0,
            confidence=0.0,
            threshold=threshold,
            model_id=model_id,
            model_name=self.statuses[model_id].label if model_id in self.statuses else "Unavailable",
            model_ready=False,
            inference_mode="unavailable",
            latency_ms=round(latency_ms, 2),
            metrics=metrics,
            warning=f"Chưa có file trọng số ({requested_label}) trong saved_models/. Hãy huấn luyện ở Project 3 trước.",
            preprocessing_viz=viz_item,
        )

    def predict_from_features(self, sample: FeatureSampleRequest) -> PredictionResponse:
        """Suy luận trực tiếp từ vector 7 đặc trưng hình học dạng bảng (Thành viên 1 — XGBoost)."""
        t0 = time.perf_counter()
        ear_avg = float(sample.EAR_avg if sample.EAR_avg is not None else (sample.EAR_left + sample.EAR_right) / 2.0)

        landmark_vec = np.array(
            [
                sample.EAR_left,
                sample.EAR_right,
                ear_avg,
                sample.MAR,
                sample.Pitch,
                sample.Yaw,
                sample.Roll,
            ],
            dtype=np.float32,
        )
        processed = {
            "face_detected": True,
            "landmark_vec": landmark_vec,
            "ear_left": sample.EAR_left,
            "ear_right": sample.EAR_right,
            "ear": ear_avg,
            "mar": sample.MAR,
            "pitch": sample.Pitch,
            "yaw": sample.Yaw,
            "roll": sample.Roll,
            "bbox": None,
        }
        metrics = _build_metrics(processed, None)

        xgb_model, _, statuses = self.resolve_model("xgb")
        xgb_status = statuses.get("xgb")
        xgb_label = xgb_status.label if xgb_status is not None else MODEL_SPECS[0]["label"]
        if xgb_model is not None:
            drowsy_prob = float(xgb_model.predict_drowsy_prob(processed))
            alert_prob = float(np.clip(1.0 - drowsy_prob, 0.0, 1.0))
            pred_cls = int(drowsy_prob >= sample.threshold)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return PredictionResponse(
                face_detected=True,
                prediction_class=pred_cls,
                prediction_label=CLASS_DISPLAY_NAMES[pred_cls],
                drowsy_prob=round(drowsy_prob, 4),
                alert_prob=round(alert_prob, 4),
                confidence=round(max(drowsy_prob, alert_prob), 4),
                threshold=sample.threshold,
                model_id="xgb",
                model_name=xgb_label,
                model_ready=True,
                inference_mode="ml_model",
                latency_ms=round(latency_ms, 2),
                metrics=metrics,
                warning=None,
            )

        if sample.allow_heuristic_fallback:
            drowsy_prob = _heuristic_drowsy_prob(ear_avg, sample.MAR, sample.Pitch)
            alert_prob = float(np.clip(1.0 - drowsy_prob, 0.0, 1.0))
            pred_cls = int(drowsy_prob >= sample.threshold)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return PredictionResponse(
                face_detected=True,
                prediction_class=pred_cls,
                prediction_label=CLASS_DISPLAY_NAMES[pred_cls],
                drowsy_prob=round(drowsy_prob, 4),
                alert_prob=round(alert_prob, 4),
                confidence=round(max(drowsy_prob, alert_prob), 4),
                threshold=sample.threshold,
                model_id="xgb",
                model_name="Heuristic EAR/MAR Fallback (Chưa có member1_xgb.joblib)",
                model_ready=False,
                inference_mode="heuristic_ear_mar_fallback",
                latency_ms=round(latency_ms, 2),
                metrics=metrics,
                warning=(
                    "Chưa có file saved_models/member1_xgb.joblib. "
                    "Đang trả về ước lượng tạm bằng quy tắc EAR/MAR/Head Pose."
                ),
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResponse(
            face_detected=True,
            prediction_class=None,
            prediction_label="Mô hình XGBoost chưa sẵn sàng",
            drowsy_prob=0.0,
            alert_prob=0.0,
            confidence=0.0,
            threshold=sample.threshold,
            model_id="xgb",
            model_name=xgb_label,
            model_ready=False,
            inference_mode="unavailable",
            latency_ms=round(latency_ms, 2),
            metrics=metrics,
            warning="Chưa có file saved_models/member1_xgb.joblib. Hãy chạy notebook 02_train_member1_xgb.ipynb.",
        )

    def compare_models_on_bgr(
        self,
        frame_bgr: np.ndarray,
        threshold: float = DROWSY_PROB_THRESHOLD,
        include_visualizations: bool = False,
    ) -> ComparePredictionResponse:
        """Tiền xử lý 1 lần và chạy so sánh đồng thời cả 3 mô hình trên cùng 1 ảnh mẫu."""
        t0 = time.perf_counter()
        processed = self.process_static_frame(frame_bgr, include_work_frame=include_visualizations)
        preprocessing_ms = (time.perf_counter() - t0) * 1000.0
        metrics = _build_metrics(processed, frame_bgr.shape)
        face_detected = bool(processed["face_detected"])

        results: List[SingleModelCompareItem] = []
        votes: List[int] = []

        models_snapshot = self.models
        statuses_snapshot = self.statuses
        for spec in MODEL_SPECS:
            mid = spec["id"]
            status_item = statuses_snapshot.get(mid)
            model = models_snapshot.get(mid)

            if not face_detected:
                results.append(
                    SingleModelCompareItem(
                        model_id=mid,
                        model_name=spec["label"],
                        available=model is not None,
                        status="Không thấy khuôn mặt",
                        prediction_class=None,
                        prediction_label="Không phát hiện khuôn mặt",
                    )
                )
                continue

            if model is None:
                results.append(
                    SingleModelCompareItem(
                        model_id=mid,
                        model_name=spec["label"],
                        available=False,
                        status=status_item.status if status_item else "Chưa có file model",
                        prediction_class=None,
                        prediction_label="Chưa huấn luyện",
                    )
                )
                continue

            mt0 = time.perf_counter()
            try:
                drowsy_prob = float(model.predict_drowsy_prob(processed))
                alert_prob = float(np.clip(1.0 - drowsy_prob, 0.0, 1.0))
                pred_cls = int(drowsy_prob >= threshold)
                votes.append(pred_cls)
                m_latency = (time.perf_counter() - mt0) * 1000.0
                results.append(
                    SingleModelCompareItem(
                        model_id=mid,
                        model_name=spec["label"],
                        available=True,
                        status="Sẵn sàng",
                        prediction_class=pred_cls,
                        prediction_label=CLASS_DISPLAY_NAMES[pred_cls],
                        drowsy_prob=round(drowsy_prob, 4),
                        alert_prob=round(alert_prob, 4),
                        latency_ms=round(m_latency, 2),
                    )
                )
            except Exception as exc:
                results.append(
                    SingleModelCompareItem(
                        model_id=mid,
                        model_name=spec["label"],
                        available=False,
                        status=f"Lỗi suy luận: {exc}",
                        prediction_class=None,
                        prediction_label="Lỗi",
                    )
                )

        warning_msg: Optional[str] = None
        if not face_detected:
            consensus = "Không phát hiện khuôn mặt"
            warning_msg = "Không tìm thấy khuôn mặt rõ nét trong ảnh mẫu."
        elif votes:
            drowsy_votes = sum(votes)
            alert_votes = len(votes) - drowsy_votes
            consensus_cls = 1 if drowsy_votes >= alert_votes else 0
            consensus = f"{CLASS_DISPLAY_NAMES[consensus_cls]} ({max(drowsy_votes, alert_votes)}/{len(votes)} mô hình đồng thuận)"
        else:
            fallback_prob = _heuristic_drowsy_prob(metrics.ear_avg, metrics.mar, metrics.pitch)
            fallback_cls = int(fallback_prob >= threshold)
            consensus = f"{CLASS_DISPLAY_NAMES[fallback_cls]} (Heuristic EAR/MAR: {fallback_prob * 100:.1f}%)"
            warning_msg = "Chưa có file trọng số ML nào trong saved_models/. Đang hiển thị nhận định tham khảo từ EAR/MAR."

        viz_list: Optional[List[PreprocessingVizItem]] = None
        if include_visualizations and face_detected:
            built = [
                build_preprocessing_viz(spec["id"], processed, fallback_frame_bgr=frame_bgr)
                for spec in MODEL_SPECS
            ]
            viz_list = [item for item in built if item is not None]

        return ComparePredictionResponse(
            face_detected=face_detected,
            threshold=threshold,
            preprocessing_ms=round(preprocessing_ms, 2),
            metrics=metrics,
            results=results,
            consensus_label=consensus,
            warning=warning_msg,
            preprocessing_viz=viz_list,
        )

    def list_reports(self, report_dir: Path = REPORT_DIR) -> ReportsResponse:
        """Đọc các file báo cáo đánh giá JSON do Project 3 (Notebooks) xuất ra trong reports/."""
        items: List[ReportSummaryItem] = []
        if report_dir.exists():
            for json_file in sorted(report_dir.glob("*.json")):
                try:
                    data = json.loads(json_file.read_text(encoding="utf-8"))
                    items.append(
                        ReportSummaryItem(
                            model_name=str(data.get("model_name", json_file.stem)),
                            file_name=json_file.name,
                            timestamp=data.get("timestamp"),
                            num_test_samples=data.get("num_test_samples"),
                            accuracy=data.get("accuracy"),
                            precision=data.get("precision"),
                            recall=data.get("recall"),
                            f1_score=data.get("f1_score"),
                            roc_auc=data.get("roc_auc"),
                            latency_ms=data.get("latency_ms"),
                            fps=data.get("fps"),
                            confusion_matrix=data.get("confusion_matrix"),
                            extra=data.get("extra"),
                        )
                    )
                except Exception as exc:
                    logger.warning("Không đọc được báo cáo %s: %s", json_file.name, exc)

        return ReportsResponse(count=len(items), reports=items)
