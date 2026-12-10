"""Track source vectorization state for each registered embedding model."""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_vector_status import DocumentVectorStatus


class VectorStatusRepository:
    """Encapsulate vectorization status lookups and upserts."""

    def __init__(self, session: AsyncSession) -> None:
        """Store the request-scoped asynchronous database session."""
        self._session = session

    async def get(
        self,
        *,
        source_type: str,
        source_id: UUID,
        embedding_model_id: UUID,
    ) -> DocumentVectorStatus | None:
        """Fetch the status row for one source and embedding model."""
        result = await self._session.execute(
            select(DocumentVectorStatus).where(
                DocumentVectorStatus.source_type == source_type,
                DocumentVectorStatus.source_id == source_id,
                DocumentVectorStatus.embedding_model_id == embedding_model_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_ready_model_id(
        self,
        *,
        source_type: str,
        source_id: UUID,
        excluding_model_id: UUID,
    ) -> UUID | None:
        """Find a completed model whose stored source text can seed a re-embedding."""
        result = await self._session.execute(
            select(DocumentVectorStatus.embedding_model_id)
            .where(
                DocumentVectorStatus.source_type == source_type,
                DocumentVectorStatus.source_id == source_id,
                DocumentVectorStatus.embedding_model_id != excluding_model_id,
                DocumentVectorStatus.status == "ready",
            )
            .order_by(DocumentVectorStatus.vectorized_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def set_status(
        self,
        *,
        source_type: str,
        source_id: UUID,
        embedding_model_id: UUID,
        content_hash: str,
        status: str,
        chunk_count: int = 0,
        error_message: str | None = None,
    ) -> None:
        """Create or update status and vectorization metadata for one source."""
        row = await self.get(
            source_type=source_type,
            source_id=source_id,
            embedding_model_id=embedding_model_id,
        )
        if row is None:
            row = DocumentVectorStatus(
                source_type=source_type,
                source_id=source_id,
                embedding_model_id=embedding_model_id,
                content_hash=content_hash,
                status=status,
            )
            self._session.add(row)
        row.content_hash = content_hash
        row.status = status
        row.chunk_count = chunk_count
        row.vectorized_at = datetime.now(UTC) if status == "ready" else None
        row.error_message = error_message
        row.last_progress_at = datetime.now(UTC)
        await self._session.flush()
