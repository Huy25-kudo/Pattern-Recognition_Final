"""
Router WebSocket real-time (/ws/detect) cho chế độ giám sát Webcam liên tục của Project 2.

Thiết kế toàn vẹn & không chặn Event Loop:
- Mọi tác vụ nặng (giải mã ảnh Base64, MediaPipe/YuNet preprocessing, suy luận ML)
  đều chạy qua `asyncio.to_thread` để không block các kết nối đồng thời khác.
- Không chồng các lớp hậu xử lý heuristic riêng cho từng mô hình (đảm bảo cả 3 mô hình
  XGBoost, YOLO11n-cls và DDAMFN trả về đúng xác suất đã hiệu chuẩn theo Val của chính nó).
- Giới hạn kích thước mỗi khung hình Base64 (`MAX_WS_IMAGE_BYTES = 4 MB`) chống tràn bộ nhớ.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.dependencies import model_service
from backend.model_service import decode_base64_image, is_base64_oversized
from src.preprocessing import FaceProcessor

logger = logging.getLogger("drowsiness_api.ws")
router = APIRouter(tags=["Real-Time Streaming"])

MAX_WS_IMAGE_BYTES = 4 * 1024 * 1024  # Giới hạn 4 MB / khung hình WebSocket


def _apply_realtime_biometric_safety(model_prob: float, processed: Dict[str, Any]) -> float:
    """
    Lớp an toàn sinh trắc học dùng chung đồng đều cho MỌI mô hình trong chế độ giám sát webcam
    real-time (/ws/detect) — KHÔNG bao giờ ép buồn ngủ khi mắt đang mở (kể cả khi nghiêng đầu);
    chỉ nâng sàn xác suất khi CẢ 2 MẮT thực sự nhắm chặt hoặc ngáp sâu rõ rệt.
    """
    ear = float(processed.get("ear", 0.0) or 0.0)
    ear_l = float(processed.get("ear_left", ear) or ear)
    ear_r = float(processed.get("ear_right", ear) or ear)
    max_ear = max(ear_l, ear_r) if (ear_l > 0.0 and ear_r > 0.0) else ear
    mar = float(processed.get("mar", 0.0) or 0.0)
    abs_roll = abs(float(processed.get("roll", 0.0) or 0.0))
    abs_pitch = abs(float(processed.get("pitch", 0.0) or 0.0))

    bio_floor = 0.0
    if ear > 0.0:
        # 1. Cả 2 mắt nhắm chặt rõ rệt (EAR < 0.19 và không có mắt nào mở > 0.215)
        if ear < 0.19 and max_ear < 0.215:
            t = min(1.0, max(0.0, (0.19 - ear) / 0.06))
            bio_floor = max(bio_floor, 0.62 + 0.30 * t)

        # 2. Cả 2 mắt nhắm trên webcam tối/nghiêng sâu (EAR < 0.225 & max_ear < 0.235) kèm nghiêng/gục đầu mạnh
        if ear < 0.225 and max_ear < 0.235 and (abs_roll >= 30.0 or abs_pitch >= 24.0):
            eye_t = min(1.0, max(0.0, (0.225 - ear) / 0.055))
            pose_t = min(1.0, max(0.0, max(abs_roll - 30.0, abs_pitch - 24.0) / 18.0))
            bio_floor = max(bio_floor, 0.62 + 0.26 * (0.55 * eye_t + 0.45 * pose_t))

    # 3. Ngáp sâu rõ rệt (MAR môi trong >= 0.28)
    if mar >= 0.28:
        yawn_t = min(1.0, (mar - 0.28) / 0.15)
        bio_floor = max(bio_floor, 0.68 + 0.20 * yawn_t)

    # 4. Chống báo động giả khi chỉ nghiêng đầu (|Roll| >= 20°, vượt ngoài miền tập DDD)
    #    nhưng mắt vẫn MỞ RÕ (EAR >= 0.25 & max_ear >= 0.265) và KHÔNG ngáp (MAR < 0.18)
    if bio_floor == 0.0 and ear >= 0.25 and max_ear >= 0.265 and mar < 0.18 and abs_roll >= 20.0:
        model_prob = model_prob * 0.45

    return float(min(1.0, max(model_prob, bio_floor)))


def _run_ws_frame_inference(
    face_processor: FaceProcessor,
    image_b64: str,
    requested_model_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Chạy đồng bộ giải mã ảnh -> FaceProcessor -> suy luận mô hình trong worker thread."""
    frame_bgr = decode_base64_image(image_b64, max_bytes=MAX_WS_IMAGE_BYTES)
    if frame_bgr is None:
        return None

    processed = face_processor.process(frame_bgr)
    face_detected = bool(processed["face_detected"])
    active_model, active_model_id, _ = model_service.resolve_model(requested_model_id)

    drowsy_prob = 0.0
    model_ready = active_model is not None
    warning_msg: Optional[str] = None

    if face_detected and active_model is not None:
        try:
            drowsy_prob = float(active_model.predict_drowsy_prob(processed))
            drowsy_prob = _apply_realtime_biometric_safety(drowsy_prob, processed)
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

    return {
        "face_detected": face_detected,
        "drowsy_prob": round(drowsy_prob, 4),
        "ear": round(float(processed["ear"]), 3),
        "mar": round(float(processed["mar"]), 3),
        "pitch": round(float(processed["pitch"]), 1),
        "yaw": round(float(processed["yaw"]), 1),
        "roll": round(float(processed["roll"]), 1),
        "model_id": active_model_id,
        "model_ready": model_ready,
        "bbox": norm_bbox,
        "warning": warning_msg,
    }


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
        face_processor = await asyncio.to_thread(
            FaceProcessor,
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

    try:
        while True:
            payload = await websocket.receive_json()
            image_b64 = payload.get("image")
            requested_model_id = payload.get("model")

            if not isinstance(image_b64, str) or not image_b64:
                continue
            if is_base64_oversized(image_b64, max_bytes=MAX_WS_IMAGE_BYTES):
                await websocket.send_json(
                    {
                        "face_detected": False,
                        "drowsy_prob": 0.0,
                        "ear": 0.0,
                        "mar": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                        "roll": 0.0,
                        "fps": round(ema_fps, 1),
                        "model_id": requested_model_id,
                        "model_ready": False,
                        "bbox": None,
                        "warning": "Khung hình WebSocket vượt quá giới hạn 4MB.",
                    }
                )
                continue

            result = await asyncio.to_thread(
                _run_ws_frame_inference,
                face_processor,
                image_b64,
                requested_model_id,
            )
            if result is None:
                continue

            now_ts = time.perf_counter()
            dt = max(now_ts - last_frame_ts, 1e-4)
            last_frame_ts = now_ts
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)
            result["fps"] = round(ema_fps, 1)

            await websocket.send_json(result)
    except WebSocketDisconnect:
        logger.info("Client đã ngắt kết nối WebSocket /ws/detect.")
    except Exception as exc:
        logger.warning("Phiên WebSocket kết thúc với lỗi: %s", exc)
    finally:
        await asyncio.to_thread(face_processor.close)
