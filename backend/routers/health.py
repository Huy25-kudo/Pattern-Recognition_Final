"""
Router hệ thống: thông tin API gốc (JSON) và kiểm tra sức khỏe (/health).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.dependencies import get_model_service
from backend.model_service import DrowsinessModelService
from backend.schemas import ApiInfoResponse, HealthResponse

router = APIRouter(tags=["System & Health"])


@router.get("/", response_model=ApiInfoResponse, summary="Thông tin Backend REST API (No UI)")
async def api_root() -> ApiInfoResponse:
    """Trả về siêu dữ liệu JSON và danh sách các endpoint chính của Project 1."""
    return ApiInfoResponse(
        project="Study Focus & Drowsiness Detection — REST API (Project 1)",
        version="2.0.0",
        mode="backend-only-json",
        docs_url="/docs",
        redoc_url="/redoc",
        endpoints={
            "health": "GET /health",
            "models": "GET /api/v1/models",
            "reload_models": "POST /api/v1/models/reload",
            "reports": "GET /api/v1/reports",
            "predict_image_upload": "POST /api/v1/predict/image",
            "predict_image_base64": "POST /api/v1/predict/image-base64",
            "predict_features": "POST /api/v1/predict/features",
            "compare_models": "POST /api/v1/predict/compare",
            "realtime_websocket": "WS /ws/detect",
        },
    )


@router.get("/health", response_model=HealthResponse, summary="Kiểm tra trạng thái hoạt động của API")
async def health_check(
    service: DrowsinessModelService = Depends(get_model_service),
) -> HealthResponse:
    """Trả về trạng thái MediaPipe FaceProcessor và số lượng mô hình đã nạp trong saved_models/."""
    loaded_ids = list(service.models.keys())
    return HealthResponse(
        status="ok" if service.face_processor_ready else "degraded",
        face_processor_ready=service.face_processor_ready,
        loaded_models_count=len(loaded_ids),
        available_model_ids=loaded_ids,
        default_model_id=service.default_model_id,
    )
