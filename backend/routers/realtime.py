"""
Router WebSocket real-time (/ws/detect) cho chế độ giám sát Webcam liên tục của Project 2.
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.dependencies import model_service
from backend.model_service import decode_base64_image
from src.preprocessing import FaceProcessor

logger = logging.getLogger("drowsiness_api.ws")
router = APIRouter(tags=["Real-Time Streaming"])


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

            if face_detected and active_model is not None:
                try:
                    drowsy_prob = float(active_model.predict_drowsy_prob(processed))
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
