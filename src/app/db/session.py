"""Create and manage the async SQLAlchemy engine and request sessions."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None
_public_engine: AsyncEngine | None = None
_public_session_factory: async_sessionmaker[AsyncSession] | None = None


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Open a short-lived session for background work outside request dependencies."""
    if _session_factory is None:
        raise RuntimeError("Database is not initialized; application lifespan is not active")
    async with _session_factory() as session:
        yield session


async def initialize_database() -> None:
    """Initialize the process engine during application startup."""
    global _engine, _session_factory, _public_engine, _public_session_factory
    if _engine is not None:
        return
    settings = get_settings()
    if settings.app_env.lower() == "production" and not settings.public_database_url:
        raise RuntimeError("PUBLIC_DATABASE_URL is required in production")
    _engine = create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args={"server_settings": {"search_path": f"{settings.db_schema},public"}},
    )
    _session_factory = async_sessionmaker(_engine, expire_on_commit=False)
    _public_engine = create_async_engine(
        settings.public_database_url or settings.database_url,
        pool_pre_ping=True,
        connect_args={
            "server_settings": {
                "search_path": "public",
                "default_transaction_read_only": "on",
            }
        },
    )
    _public_session_factory = async_sessionmaker(_public_engine, expire_on_commit=False)


async def dispose_database() -> None:
    """Dispose the process engine during graceful application shutdown."""
    global _engine, _session_factory, _public_engine, _public_session_factory
    if _engine is not None:
        await _engine.dispose()
    if _public_engine is not None and _public_engine is not _engine:
        await _public_engine.dispose()
    _engine = None
    _session_factory = None
    _public_engine = None
    _public_session_factory = None


async def get_db() -> AsyncIterator[AsyncSession]:
    """Yield a request-scoped async session and always close it afterward."""
    if _session_factory is None:
        raise RuntimeError("Database is not initialized; application lifespan is not active")
    async with _session_factory() as session:
        # Request-scoped sessions prevent concurrent requests sharing transaction state.
        yield session


async def get_public_db() -> AsyncIterator[AsyncSession]:
    """Yield a read-only session for explicitly mapped public-schema tables."""
    if _public_session_factory is None:
        raise RuntimeError("Public database is not initialized; application lifespan is not active")
    async with _public_session_factory() as session:
        # Enforce read-only behavior at the transaction level even when local development
        # falls back to DATABASE_URL. Production should still use a least-privilege DB role.
        await session.execute(text("SET TRANSACTION READ ONLY"))
        yield session
