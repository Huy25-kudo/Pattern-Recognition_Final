"""
Project 1 — FastAPI REST API Entrypoint (Backend Only — No UI).

Kiến trúc tham khảo: "Building Data Science Applications with FastAPI":
- Tách tầng rõ ràng: schemas.py (Pydantic v2) -> model_service.py (ML/MediaPipe)
  -> dependencies.py (DI) -> routers/ (REST endpoints).
- Quản lý tài nguyên bằng `lifespan` (nạp mô hình khi khởi động, giải phóng khi tắt).
- Bật CORS để Project 2 (Frontend UI) ở port khác (vd: 3000) gọi trực tiếp REST API & WebSocket.
- Tự động cung cấp OpenAPI Swagger UI tại `/docs` và ReDoc tại `/redoc`.

Cách chạy từ thư mục gốc `drowsiness_project/`:
    uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.dependencies import model_service
from backend.routers import health, models, predict, realtime

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Vòng đời ứng dụng FastAPI: nạp mô hình khi bật và dọn dẹp tài nguyên khi tắt."""
    model_service.startup()
    yield
    model_service.shutdown()


def create_app() -> FastAPI:
    application = FastAPI(
        title="Study Focus & Drowsiness Detection — REST API (Project 1)",
        description=(
            "Backend REST API (No UI) triển khai 3 mô hình phát hiện buồn ngủ "
            "(XGBoost, YOLO11n-cls, DDAMFN). Nhận đầu vào mẫu (ảnh khuôn mặt hoặc "
            "vector đặc trưng EAR/MAR/Head Pose) và trả về dữ liệu JSON chuẩn hóa."
        ),
        version="2.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Cho phép Project 2 (Frontend chạy tách biệt ở port 3000/5173/8501...) gọi API
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Đăng ký các Router chuyên biệt
    application.include_router(health.router)
    application.include_router(models.router)
    application.include_router(predict.router)
    application.include_router(realtime.router)

    # Alias tương thích ngược với các client cũ gọi /api/models
    @application.get("/api/models", include_in_schema=False)
    async def legacy_list_models():
        return model_service.get_catalog()

    @application.post("/api/models/reload", include_in_schema=False)
    async def legacy_reload_models():
        return await asyncio.to_thread(model_service.scan_and_load)

    return application


app = create_app()
