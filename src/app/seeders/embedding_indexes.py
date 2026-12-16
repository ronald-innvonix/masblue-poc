"""Provision dimension-specific HNSW indexes for configured embedding models."""

import asyncio

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import get_settings
from app.repositories.chunk_repo import ChunkRepository


async def provision_indexes() -> None:
    """Create partial vector indexes using the configured database migration role."""
    settings = get_settings()
    engine = create_async_engine(
        settings.sqlalchemy_url,
        pool_pre_ping=True,
        connect_args={"server_settings": {"search_path": f"{settings.db_schema},public"}},
    )
    try:
        async with engine.begin() as connection:
            result = await connection.execute(
                text(
                    f'SELECT id, dimensions FROM "{settings.db_schema}"."models" '
                    "WHERE type = 'embedding' AND dimensions IS NOT NULL"
                )
            )
            models = result.all()
            needs_halfvec = any(2000 < dimensions <= 4000 for _, dimensions in models)
            if needs_halfvec and not await connection.scalar(
                text("SELECT to_regtype('halfvec') IS NOT NULL")
            ):
                extension = await connection.execute(
                    text(
                        "SELECT e.extversion, n.nspname "
                        "FROM pg_extension AS e "
                        "JOIN pg_namespace AS n ON n.oid = e.extnamespace "
                        "WHERE e.extname = 'vector'"
                    )
                )
                installed = extension.one_or_none()
                installed_version = (
                    f"{installed.extversion} in schema {installed.nspname}"
                    if installed is not None
                    else "not installed"
                )
                raise RuntimeError(
                    "A configured embedding model needs halfvec, but it is not visible. "
                    f"pgvector is {installed_version}. Ensure the extension is installed in "
                    "the app search path and is version 0.7.0 or newer."
                )
            for model_id, dimensions in models:
                statement = ChunkRepository.hnsw_index_statement(
                    schema=settings.db_schema,
                    embedding_model_id=model_id,
                    dimensions=dimensions,
                )
                if statement is not None:
                    await connection.execute(text(statement))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(provision_indexes())
