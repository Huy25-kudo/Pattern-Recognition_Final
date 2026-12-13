"""
Entrypoint tương thích ngược (Legacy All-in-One).

Dự án đã được tách chuẩn thành 3 Project độc lập:
- Project 1 (Backend REST API — No UI): `uvicorn backend.main:app --reload --port 8000`
- Project 2 (Frontend UI Demo):         `python frontend/serve.py --port 3000`
- Project 3 (Jupyter Notebooks):        `notebooks/`

File `web/app.py` này chỉ giữ lại để các lệnh cũ (`uvicorn web.app:app --reload`)
vẫn chạy trơn tru bằng cách gắn trực tiếp toàn bộ Backend REST API (`backend.main`)
kèm phục vụ tĩnh giao diện `frontend/` trên cùng một cổng 8000.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_STATIC_DIR = FRONTEND_DIR / "static"

app = create_app()

# Gỡ route JSON gốc '/' của bản API-only để trả về trang UI ở chế độ tương thích gộp
app.router.routes = [
    route for route in app.router.routes if getattr(route, "path", None) != "/"
]

if FRONTEND_STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_STATIC_DIR)), name="frontend_static")


@app.get("/", include_in_schema=False)
async def serve_frontend_index():
    """Phục vụ giao diện Project 2 khi chạy ở chế độ gộp tương thích ngược."""
    return FileResponse(FRONTEND_DIR / "index.html")
