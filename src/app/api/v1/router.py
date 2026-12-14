"""Versioned API router registration."""

from fastapi import APIRouter

from app.api.v1.chat import router as chat_router
from app.api.v1.health import router as health_router
from app.api.v1.manuals import router as manuals_router
from app.api.v1.model import router as model_router

api_router = APIRouter()
api_router.include_router(health_router, tags=["health"])
api_router.include_router(chat_router, prefix="/chat", tags=["chat"])
api_router.include_router(model_router, prefix="/chat", tags=["chat-models"])
api_router.include_router(manuals_router, prefix="/manuals", tags=["manuals"])
