"""
Router WebSocket real-time (/ws/detect) cho chế độ giám sát Webcam liên tục của Project 2.
"""

from __future__ import annotations

from collections import deque
import logging
import math
import time
from typing import Deque, Dict, Optional

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.dependencies import model_service
from backend.model_service import decode_base64_image
from src.preprocessing import FaceProcessor

logger = logging.getLogger("drowsiness_api.ws")
router = APIRouter(tags=["Real-Time Streaming"])


class _YoloRealtimeCalibrator:
    """
    Bộ hiệu chuẩn trực tuyến gọn nhẹ riêng cho model YOLO trên phiên WebSocket:
      1. Học ngưỡng mắt mở cá nhân (`baseline_ear`, `baseline_logit`) từ các khung hình tỉnh táo đầu phiên
         (giải quyết triệt để lệch domain kích thước mắt người Việt/châu Á so với bộ DDD).
      2. Làm mượt EMA theo thời gian (tránh nhấp nháy báo động giả khi chớp mắt nhanh hoặc nghiêng đầu đột ngột),
         nhưng phản ứng tức thì (<0.25s) khi mắt thực sự nhắm (`ear_ratio < 0.78`) hoặc ngáp (`mar >= 0.25`).
    """

    def __init__(self, max_samples: int = 35) -> None:
        self._awake_ears: Deque[float] = deque(maxlen=max_samples)
        self._awake_logits: Deque[float] = deque(maxlen=max_samples)
        self._ema_prob: Optional[float] = None
        self._last_face_ts: float = 0.0

    def reset(self) -> None:
        self._awake_ears.clear()
        self._awake_logits.clear()
        self._ema_prob = None
        self._last_face_ts = 0.0

    def update(self, raw_prob: float, processed: Dict[str, object], now_ts: float) -> float:
        if self._last_face_ts > 0.0 and (now_ts - self._last_face_ts) > 4.0:
            self.reset()
        self._last_face_ts = now_ts

        ear = float(processed.get("ear", 0.0) or 0.0)
        mar = float(processed.get("mar", 0.0) or 0.0)
        abs_roll = abs(float(processed.get("roll", 0.0) or 0.0))
        abs_yaw = abs(float(processed.get("yaw", 0.0) or 0.0))

        p = float(np.clip(raw_prob, 1e-4, 1.0 - 1e-4))
        logit = math.log(p / (1.0 - p))

        # Thu thập baseline cá nhân khi người dùng nhìn thẳng, mắt mở tự nhiên & không ngáp
        if ear >= 0.20 and mar < 0.18 and abs_roll <= 18.0 and abs_yaw <= 20.0:
            if len(self._awake_ears) < 15 or p < 0.72:
                self._awake_ears.append(ear)
                self._awake_logits.append(logit)

        adj_logit = logit
        is_tilted_awake = False
        if len(self._awake_ears) >= 5 and ear > 0.0:
            base_ear = float(np.percentile(list(self._awake_ears), 65))
            base_logit = float(np.median(list(self._awake_logits)))
            ear_ratio = ear / max(base_ear, 0.18)

            # Nếu đang nhắm mắt so với chuẩn cá nhân hoặc đang ngáp -> KHÔNG kìm hãm
            if mar < 0.22 and ear >= 0.185 and ear_ratio >= 0.85:
                ratio_strength = float(np.clip((ear_ratio - 0.84) / 0.14, 0.0, 1.0))
                # Dịch nhẹ phần thiên kiến dương của người dùng về vùng tỉnh táo (~0.15-0.28)
                personal_bias = float(np.clip(base_logit + 0.9, 0.0, 1.45))
                adj_logit -= personal_bias * ratio_strength
                if abs_roll >= 14.0 or abs_yaw >= 16.0:
                    is_tilted_awake = True
                    adj_logit -= 0.65 * ratio_strength

        adj_prob = float(np.clip(1.0 / (1.0 + math.exp(-adj_logit)), 0.0, 1.0))

        if self._ema_prob is None:
            self._ema_prob = adj_prob
        else:
            if is_tilted_awake:
                alpha = 0.22
            elif adj_prob > self._ema_prob:
                alpha = 0.45
            else:
                alpha = 0.35
            self._ema_prob = alpha * adj_prob + (1.0 - alpha) * self._ema_prob

        return float(np.clip(self._ema_prob, 0.0, 1.0))


@router.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    """
    WebSocket real-time nhận khung hình webcam (10-15 FPS) từ Frontend (Project 2),
    chạy MediaPipe FaceProcessor 1 lần rồi đưa vào mô hình đang chọn.

    Input JSON từ Frontend:
        {"image": "data:image/jpeg;base64,...", "model": "xgb" | "yolo" | "ddamfn"}

    Output JSON trả về:
        {"face_detected", "drowsy_prob", "ear", "mar", "pitch", "yaw", "roll",
         "fps", "model_id", "model_ready", "bbox", "warning"}
    """
    await websocket.accept()

    try:
        face_processor = FaceProcessor(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except Exception as exc:
        logger.error("Không thể khởi tạo MediaPipe FaceProcessor: %s", exc)
        await websocket.send_json(
            {
                "face_detected": False,
                "drowsy_prob": 0.0,
                "ear": 0.0,
                "mar": 0.0,
                "fps": 0.0,
                "model_ready": False,
                "error": str(exc),
            }
        )
        await websocket.close()
        return

    ema_fps = 0.0
    last_frame_ts = time.perf_counter()
    yolo_calibrator = _YoloRealtimeCalibrator()
    prev_model_id: Optional[str] = None

    try:
        while True:
            payload = await websocket.receive_json()
            image_b64 = payload.get("image")
            requested_model_id = payload.get("model")

            frame_bgr = decode_base64_image(image_b64)
            if frame_bgr is None:
                continue

            now_ts = time.perf_counter()
            dt = max(now_ts - last_frame_ts, 1e-4)
            last_frame_ts = now_ts
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)

            processed = face_processor.process(frame_bgr)
            face_detected = bool(processed["face_detected"])

            active_model = model_service.get_model(requested_model_id)
            active_model_id = model_service.resolve_active_model_id(requested_model_id)

            drowsy_prob = 0.0
            model_ready = active_model is not None
            warning_msg = None

            if prev_model_id != active_model_id:
                yolo_calibrator.reset()
                prev_model_id = active_model_id

            if face_detected and active_model is not None:
                try:
                    drowsy_prob = float(active_model.predict_drowsy_prob(processed))
                    if active_model_id == "yolo":
                        drowsy_prob = yolo_calibrator.update(drowsy_prob, processed, now_ts)
                except Exception as exc:
                    logger.warning("Lỗi suy luận mô hình [%s]: %s", active_model_id, exc)
                    warning_msg = f"Lỗi suy luận: {exc}"
            elif not model_ready:
                warning_msg = "Chưa có file model trong saved_models/ — chỉ theo dõi EAR/MAR"

            norm_bbox = None
            if processed["bbox"] is not None:
                img_h, img_w = frame_bgr.shape[:2]
                x1, y1, x2, y2 = processed["bbox"]
                norm_bbox = [
                    round(x1 / img_w, 4),
                    round(y1 / img_h, 4),
                    round(x2 / img_w, 4),
                    round(y2 / img_h, 4),
                ]

            await websocket.send_json(
                {
                    "face_detected": face_detected,
                    "drowsy_prob": round(drowsy_prob, 4),
                    "ear": round(float(processed["ear"]), 3),
                    "mar": round(float(processed["mar"]), 3),
                    "pitch": round(float(processed["pitch"]), 1),
                    "yaw": round(float(processed["yaw"]), 1),
                    "roll": round(float(processed["roll"]), 1),
                    "fps": round(ema_fps, 1),
                    "model_id": active_model_id,
                    "model_ready": model_ready,
                    "bbox": norm_bbox,
                    "warning": warning_msg,
                }
            )
    except WebSocketDisconnect:
        logger.info("Client đã ngắt kết nối WebSocket /ws/detect.")
    except Exception as exc:
        logger.warning("Phiên WebSocket kết thúc với lỗi: %s", exc)
    finally:
        face_processor.close()
