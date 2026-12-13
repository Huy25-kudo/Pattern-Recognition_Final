"""
Dependency Injection chuẩn FastAPI cho Project 1 (Backend REST API).
"""

from __future__ import annotations

from backend.model_service import DrowsinessModelService

# Singleton service quản lý vòng đời mô hình trong suốt tiến trình FastAPI
model_service = DrowsinessModelService()


def get_model_service() -> DrowsinessModelService:
    """FastAPI Dependency trả về instance DrowsinessModelService."""
    return model_service
