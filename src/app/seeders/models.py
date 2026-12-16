"""Seed active Gemini conversation and embedding models into the registry."""

import asyncio
from datetime import UTC, datetime
from getpass import getpass
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.models.embedding_model import EmbeddingModel, EmbeddingModelType

_GEMINI_CONVERSATION_MODEL = {
    "provider": "gemini",
    "base_url": None,
    "model_name": "gemini-3.1-flash-lite",
    "is_active": True,
    "type": EmbeddingModelType.CONVERSATION,
}
_GEMINI_EMBEDDING_MODEL = {
    "provider": "gemini",
    "base_url": None,
    "model_name": "gemini-embedding-2",
    "dimensions": 3072,
    "distance_metric": "cosine",
    "is_active": True,
    "type": EmbeddingModelType.EMBEDDING,
}


async def _upsert_active_model(
    session: AsyncSession,
    model_data: dict[str, Any],
) -> None:
    """Activate one configured model and deactivate other models of its type."""
    await session.execute(
        update(EmbeddingModel)
        .where(
            EmbeddingModel.type == model_data["type"],
            EmbeddingModel.is_active.is_(True),
        )
        .values(is_active=False)
    )
    result = await session.execute(
        select(EmbeddingModel).where(
            EmbeddingModel.provider == model_data["provider"],
            EmbeddingModel.model_name == model_data["model_name"],
            EmbeddingModel.type == model_data["type"],
        )
    )
    model = result.scalar_one_or_none()
    if model is None:
        model = EmbeddingModel(**model_data)
        session.add(model)
    else:
        for field, value in model_data.items():
            setattr(model, field, value)
    model.activated_at = datetime.now(UTC)


async def seed_models() -> None:
    """Upsert Gemini conversation and embedding models using one API key."""
    settings = get_settings()
    api_key = getpass("Gemini API key: ")
    models = (
        {**_GEMINI_CONVERSATION_MODEL, "api_key": api_key},
        {**_GEMINI_EMBEDDING_MODEL, "api_key": api_key},
    )
    engine = create_async_engine(
        settings.sqlalchemy_url,
        pool_pre_ping=True,
        connect_args={"server_settings": {"search_path": settings.db_schema}},
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with session_factory() as session:
            for model_data in models:
                await _upsert_active_model(session, model_data)
            await session.commit()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed_models())
