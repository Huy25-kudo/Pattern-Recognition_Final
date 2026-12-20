"""
Router suy luận REST API (Input: Sample -> Output: JSON Data).

Các endpoint chính:
- POST /api/v1/predict/image        : Upload file ảnh mẫu (multipart/form-data) -> JSON kết quả
- POST /api/v1/predict/image-base64 : Gửi ảnh mã hóa Base64 dạng JSON -> JSON kết quả
- POST /api/v1/predict/features     : Gửi mẫu bảng 7 đặc trưng (EAR/MAR/Head Pose) -> JSON kết quả
- POST /api/v1/predict/compare      : Upload 1 ảnh mẫu -> So sánh đồng thời cả 3 mô hình
"""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from backend.dependencies import get_model_service
from backend.model_service import (
    DrowsinessModelService,
    MAX_IMAGE_BYTES,
    decode_base64_image,
    decode_image_bytes,
    is_base64_oversized,
)
from backend.schemas import (
    Base64ImageRequest,
    ComparePredictionResponse,
    FeatureSampleRequest,
    ModelIdType,
    PredictionResponse,
)
from src.config import DROWSY_PROB_THRESHOLD

router = APIRouter(prefix="/api/v1/predict", tags=["Inference (Sample -> JSON)"])


@router.post(
    "/image",
    response_model=PredictionResponse,
    summary="Dự đoán buồn ngủ từ file ảnh mẫu (Multipart Upload -> JSON)",
)
async def predict_image_upload(
    file: UploadFile = File(..., description="File ảnh khuôn mặt (JPEG, PNG, WEBP, BMP)"),
    model_id: Optional[ModelIdType] = Form(
        default=None,
        description="Mã mô hình muốn dùng (xgb | yolo | ddamfn). Bỏ trống để chọn mặc định.",
    ),
    threshold: float = Form(
        default=DROWSY_PROB_THRESHOLD,
        ge=0.05,
        le=0.95,
        description="Ngưỡng xác suất phân loại Buồn ngủ",
    ),
    allow_heuristic_fallback: bool = Form(
        default=True,
        description="Ước lượng tạm theo EAR/MAR nếu chưa có file trọng số trong saved_models/",
    ),
    include_visualizations: bool = Form(
        default=False,
        description="Trả kèm ảnh quét khuôn mặt và ảnh đầu vào thực tế của mô hình (Data URL base64)",
    ),
    service: DrowsinessModelService = Depends(get_model_service),
) -> PredictionResponse:
    """Nhận 1 ảnh khuôn mặt (sample), trích xuất đặc trưng MediaPipe và trả về kết quả JSON."""
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File ảnh tải lên bị rỗng.",
        )
    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Kích thước ảnh vượt quá giới hạn 10MB.",
        )

    frame_bgr = await asyncio.to_thread(decode_image_bytes, img_bytes)
    if frame_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không thể giải mã ảnh. Vui lòng gửi file ảnh hợp lệ (JPEG/PNG/WEBP/BMP).",
        )

    try:
        return await asyncio.to_thread(
            service.predict_from_bgr,
            frame_bgr=frame_bgr,
            model_id=model_id,
            threshold=threshold,
            allow_heuristic_fallback=allow_heuristic_fallback,
            include_visualizations=include_visualizations,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post(
    "/image-base64",
    response_model=PredictionResponse,
    summary="Dự đoán buồn ngủ từ ảnh mã hóa Base64 (JSON -> JSON)",
)
async def predict_image_base64(
    payload: Base64ImageRequest,
    service: DrowsinessModelService = Depends(get_model_service),
) -> PredictionResponse:
    """Nhận chuỗi ảnh Base64/Data URL trong JSON body và trả về kết quả dự đoán JSON."""
    if is_base64_oversized(payload.image, max_bytes=MAX_IMAGE_BYTES):
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Kích thước ảnh Base64 vượt quá giới hạn 10MB.",
        )

    frame_bgr = await asyncio.to_thread(decode_base64_image, payload.image, MAX_IMAGE_BYTES)
    if frame_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Chuỗi ảnh Base64 không hợp lệ hoặc không thể giải mã.",
        )

    try:
        return await asyncio.to_thread(
            service.predict_from_bgr,
            frame_bgr=frame_bgr,
            model_id=payload.model_id,
            threshold=payload.threshold,
            allow_heuristic_fallback=payload.allow_heuristic_fallback,
            include_visualizations=payload.include_visualizations,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post(
    "/features",
    response_model=PredictionResponse,
    summary="Dự đoán buồn ngủ từ mẫu đặc trưng dạng bảng 7 chiều (JSON -> JSON)",
)
async def predict_from_features(
    sample: FeatureSampleRequest,
    service: DrowsinessModelService = Depends(get_model_service),
) -> PredictionResponse:
    """
    Nhận 1 mẫu đặc trưng hình học `[EAR_left, EAR_right, EAR_avg, MAR, Pitch, Yaw, Roll]`
    và trả về dự đoán JSON từ mô hình XGBoost (Thành viên 1).
    """
    return await asyncio.to_thread(service.predict_from_features, sample)


@router.post(
    "/compare",
    response_model=ComparePredictionResponse,
    summary="So sánh đồng thời cả 3 mô hình trên cùng 1 ảnh mẫu",
)
async def compare_models_on_image(
    file: UploadFile = File(..., description="File ảnh khuôn mặt mẫu để chạy so sánh 3 mô hình"),
    threshold: float = Form(
        default=DROWSY_PROB_THRESHOLD,
        ge=0.05,
        le=0.95,
        description="Ngưỡng xác suất phân loại Buồn ngủ",
    ),
    include_visualizations: bool = Form(
        default=False,
        description="Trả kèm ảnh quét khuôn mặt và ảnh đầu vào thực tế của cả 3 mô hình",
    ),
    service: DrowsinessModelService = Depends(get_model_service),
) -> ComparePredictionResponse:
    """Tiền xử lý 1 lần bằng MediaPipe và chạy song song XGBoost, YOLO11n-cls, DDAMFN."""
    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File ảnh tải lên bị rỗng.",
        )
    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Kích thước ảnh vượt quá giới hạn 10MB.",
        )

    frame_bgr = await asyncio.to_thread(decode_image_bytes, img_bytes)
    if frame_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không thể giải mã ảnh mẫu.",
        )

    try:
        return await asyncio.to_thread(
            service.compare_models_on_bgr,
            frame_bgr=frame_bgr,
            threshold=threshold,
            include_visualizations=include_visualizations,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
