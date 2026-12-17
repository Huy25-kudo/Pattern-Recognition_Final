"""
Router quản lý danh mục 3 mô hình Plug-and-Play và báo cáo đánh giá từ Project 3.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from backend.dependencies import get_model_service
from backend.model_service import DrowsinessModelService
from backend.schemas import ModelCatalogResponse, ReportsResponse

router = APIRouter(prefix="/api/v1", tags=["Models & Evaluation Reports"])


@router.get(
    "/models",
    response_model=ModelCatalogResponse,
    summary="Liệt kê 3 mô hình và trạng thái sẵn sàng",
)
async def list_models(
    service: DrowsinessModelService = Depends(get_model_service),
) -> ModelCatalogResponse:
    """Trả về danh sách 3 mô hình (XGBoost, YOLO11n-cls, DDAMFN) cùng trạng thái nạp."""
    return service.get_catalog()


@router.post(
    "/models/reload",
    response_model=ModelCatalogResponse,
    summary="Nạp nóng (hot-reload) trọng số mới từ saved_models/",
)
async def reload_models(
    service: DrowsinessModelService = Depends(get_model_service),
) -> ModelCatalogResponse:
    """Quét lại thư mục `saved_models/` để nạp mô hình mới huấn luyện mà không cần restart server."""
    return await asyncio.to_thread(service.scan_and_load)


@router.get(
    "/reports",
    response_model=ReportsResponse,
    summary="Đọc các báo cáo đánh giá JSON từ Project 3 (reports/)",
)
async def list_reports(
    service: DrowsinessModelService = Depends(get_model_service),
) -> ReportsResponse:
    """Trả về Accuracy, Precision, Recall, F1-Score, Latency/FPS từ thư mục `reports/*.json`."""
    return service.list_reports()
