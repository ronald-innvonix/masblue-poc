"""List manual documents and expose their current indexing details."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from app.core.exceptions import AppError
from app.models.document_vector_status import DocumentVectorStatus
from app.models.embedding_model import EmbeddingModelType
from app.models.manual_document import ManualDocument
from app.repositories.manual_document_repo import (
    ManualDocumentAdminRecord,
    ManualDocumentRepository,
)
from app.repositories.model_repo import ModelRepository
from app.repositories.vector_status_repo import VectorStatusRepository


@dataclass(frozen=True, slots=True)
class ManualDocumentDetail:
    """Combine one manual with its active embedding model status."""

    document: ManualDocument
    status: str
    chunk_count: int
    vectorized_at: datetime | None
    last_progress_at: datetime | None


class ManualQueryService:
    """Provide paginated manual listing and active-model detail queries."""

    def __init__(
        self,
        *,
        manuals: ManualDocumentRepository,
        models: ModelRepository,
        statuses: VectorStatusRepository,
    ) -> None:
        """Store repositories used for manual administration queries."""
        self._manuals = manuals
        self._models = models
        self._statuses = statuses

    async def list_documents(
        self,
        *,
        page: int,
        page_size: int,
        search: str | None,
        version: str | None,
        status: str | None,
    ) -> tuple[list[ManualDocumentAdminRecord], int]:
        """Return matching manual records for the current embedding model."""
        model = await self._models.get_active_by_type(EmbeddingModelType.EMBEDDING)
        return await self._manuals.list_for_admin(
            page=page,
            page_size=page_size,
            search=search,
            version=version,
            status=status,
            embedding_model_id=model.id if model is not None else None,
        )

    async def get_document(self, document_id: UUID) -> ManualDocumentDetail:
        """Return one manual and its active embedding model progress metadata."""
        document = await self._manuals.get_by_id(document_id)
        if document is None:
            raise AppError("MANUAL_NOT_FOUND", "Manual document not found", 404)

        model = await self._models.get_active_by_type(EmbeddingModelType.EMBEDDING)
        vector_status: DocumentVectorStatus | None = None
        if model is not None:
            vector_status = await self._statuses.get(
                source_type="manual_document",
                source_id=document.id,
                embedding_model_id=model.id,
            )

        status = vector_status.status if vector_status is not None else "not_indexed"
        if (
            status == "ready"
            and document.module_content.get("image_analysis_status") == "partial_images"
        ):
            status = "partial_images"

        return ManualDocumentDetail(
            document=document,
            status=status,
            chunk_count=vector_status.chunk_count if vector_status is not None else 0,
            vectorized_at=vector_status.vectorized_at if vector_status is not None else None,
            last_progress_at=(
                vector_status.last_progress_at if vector_status is not None else None
            ),
        )

    async def get_published_source(self, document_id: UUID) -> ManualDocument:
        """Return source material only when the manual is published for chat users."""
        document = await self._manuals.get_by_id(document_id)
        if document is None or document.status != "published":
            raise AppError("MANUAL_NOT_FOUND", "Manual source not found", 404)
        return document
