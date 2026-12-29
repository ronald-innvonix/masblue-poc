"""Persist authored help-manual modules and their extracted document content."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import and_, case, func, literal, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_vector_status import DocumentVectorStatus
from app.models.manual_document import ManualDocument


@dataclass(frozen=True, slots=True)
class ManualDocumentSummary:
    """Small manual projection used during retrieval without loading large JSON content."""

    id: UUID
    flow_key: str
    title: str
    content_hash: str
    source_format: str | None


@dataclass(frozen=True, slots=True)
class ManualDocumentAdminRecord:
    """Expose manual metadata and active-model indexing state to administrators."""

    id: UUID
    flow_key: str
    product_type: str
    title: str
    version: str
    token_count: int | None
    status: str
    created_at: datetime
    chunk_count: int
    vectorized_at: datetime | None
    last_progress_at: datetime | None


class ManualDocumentRepository:
    """Encapsulate manual document lookup and idempotent upsert operations."""

    def __init__(self, session: AsyncSession) -> None:
        """Store the request-scoped asynchronous database session."""
        self._session = session

    async def get_by_flow_key(self, flow_key: str) -> ManualDocument | None:
        """Fetch one manual by its stable flow key."""
        result = await self._session.execute(
            select(ManualDocument).where(ManualDocument.flow_key == flow_key)
        )
        return result.scalar_one_or_none()

    async def get_by_id(self, document_id: UUID) -> ManualDocument | None:
        """Fetch one manual by its identifier."""
        result = await self._session.execute(
            select(ManualDocument).where(ManualDocument.id == document_id)
        )
        return result.scalar_one_or_none()

    async def list_for_admin(
        self,
        *,
        page: int,
        page_size: int,
        search: str | None,
        version: str | None,
        status: str | None,
        embedding_model_id: UUID | None,
    ) -> tuple[list[ManualDocumentAdminRecord], int]:
        """Return a filtered page of manuals with status for the active embedding model."""
        join_condition = and_(
            DocumentVectorStatus.source_type == "manual_document",
            DocumentVectorStatus.source_id == ManualDocument.id,
            DocumentVectorStatus.embedding_model_id == embedding_model_id,
        )
        image_analysis_status = ManualDocument.module_content[
            "image_analysis_status"
        ].as_string()
        status_column = case(
            (
                and_(
                    DocumentVectorStatus.status == "ready",
                    image_analysis_status == "partial_images",
                ),
                "partial_images",
            ),
            else_=func.coalesce(DocumentVectorStatus.status, literal("not_indexed")),
        )
        predicates = []
        if search:
            escaped = search.replace("!", "!!").replace("%", "!%").replace("_", "!_")
            term = f"%{escaped}%"
            predicates.append(
                or_(
                    ManualDocument.flow_key.ilike(term, escape="!"),
                    ManualDocument.product_type.ilike(term, escape="!"),
                    ManualDocument.title.ilike(term, escape="!"),
                )
            )
        if version:
            predicates.append(ManualDocument.version == version)
        if status == "not_indexed":
            predicates.append(DocumentVectorStatus.id.is_(None))
        elif status == "partial_images":
            predicates.append(
                and_(
                    DocumentVectorStatus.status == "ready",
                    image_analysis_status == "partial_images",
                )
            )
        elif status:
            predicates.append(DocumentVectorStatus.status == status)

        count_query = (
            select(func.count(ManualDocument.id))
            .select_from(ManualDocument)
            .outerjoin(DocumentVectorStatus, join_condition)
        )
        query = (
            select(
                ManualDocument.id,
                ManualDocument.flow_key,
                ManualDocument.product_type,
                ManualDocument.title,
                ManualDocument.version,
                ManualDocument.token_count,
                status_column.label("status"),
                ManualDocument.created_at,
                func.coalesce(DocumentVectorStatus.chunk_count, 0).label("chunk_count"),
                DocumentVectorStatus.vectorized_at,
                DocumentVectorStatus.last_progress_at,
            )
            .select_from(ManualDocument)
            .outerjoin(DocumentVectorStatus, join_condition)
        )
        if predicates:
            count_query = count_query.where(*predicates)
            query = query.where(*predicates)

        total = int((await self._session.execute(count_query)).scalar_one())
        result = await self._session.execute(
            query.order_by(ManualDocument.created_at.desc(), ManualDocument.id)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        records = [
            ManualDocumentAdminRecord(**row)
            for row in result.mappings().all()
        ]
        return records, total

    async def release_pdf_page_text(self, document_id: UUID) -> None:
        """Drop the duplicate PDF extraction after vectors are complete."""
        document = await self.get_by_id(document_id)
        if document is None or document.module_content.get("source_format") != "pdf":
            return
        pages = document.module_content.get("pages")
        if not isinstance(pages, list):
            return
        document.module_content = {
            "source_filename": document.module_content.get("source_filename"),
            "source_format": "pdf",
            "page_count": len(pages),
            "text_storage": "document_chunk",
            "image_analysis_status": (
                "partial_images"
                if any(
                    isinstance(page, dict) and page.get("image_analysis_failed")
                    for page in pages
                )
                else "complete"
            ),
        }
        await self._session.flush()

    async def purge_expired_pdf_page_text(self, document_id: UUID) -> bool:
        """Remove retained PDF extraction text after its longer retry window expires."""
        document = await self.get_by_id(document_id)
        if document is None or document.module_content.get("source_format") != "pdf":
            return False
        pages = document.module_content.get("pages")
        if document.module_content.get("text_storage") == "purged":
            return False
        document.module_content = {
            "source_filename": document.module_content.get("source_filename"),
            "source_format": "pdf",
            "page_count": (
                len(pages)
                if isinstance(pages, list)
                else document.module_content.get("page_count", 0)
            ),
            "text_storage": "purged",
        }
        await self._session.flush()
        return True

    async def list_published(self) -> list[ManualDocumentSummary]:
        """List retrieval metadata without selecting potentially large module JSON."""
        result = await self._session.execute(
            select(
                ManualDocument.id,
                ManualDocument.flow_key,
                ManualDocument.title,
                ManualDocument.content_hash,
                ManualDocument.module_content["source_format"].as_string().label("source_format"),
            )
            .where(ManualDocument.status == "published")
            .order_by(ManualDocument.flow_key, ManualDocument.id)
        )
        return [ManualDocumentSummary(**row) for row in result.mappings().all()]

    async def upsert(
        self,
        *,
        flow_key: str,
        product_type: str,
        title: str,
        module_content: dict[str, Any],
        version: str,
        content_hash: str,
        token_count: int,
        source_file: bytes | None = None,
    ) -> tuple[ManualDocument, bool]:
        """Create or update one manual and report whether its content changed."""
        document = await self.get_by_flow_key(flow_key)
        if (
            document is not None
            and document.content_hash == content_hash
            and document.module_content == module_content
            and document.source_file == source_file
        ):
            return document, False
        if document is None:
            document = ManualDocument(
                flow_key=flow_key,
                product_type=product_type,
                title=title,
                module_content=module_content,
                version=version,
                content_hash=content_hash,
                token_count=token_count,
                source_file=source_file,
            )
            self._session.add(document)
        else:
            document.product_type = product_type
            document.title = title
            document.module_content = module_content
            document.version = version
            document.content_hash = content_hash
            document.token_count = token_count
            document.source_file = source_file
        await self._session.flush()
        return document, True
