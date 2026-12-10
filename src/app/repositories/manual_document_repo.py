"""Persist authored help-manual modules and their extracted document content."""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.manual_document import ManualDocument


@dataclass(frozen=True, slots=True)
class ManualDocumentSummary:
    """Small manual projection used during retrieval without loading large JSON content."""

    id: UUID
    flow_key: str
    title: str
    content_hash: str
    source_format: str | None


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
    ) -> tuple[ManualDocument, bool]:
        """Create or update one manual and report whether its content changed."""
        document = await self.get_by_flow_key(flow_key)
        if (
            document is not None
            and document.content_hash == content_hash
            and document.module_content == module_content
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
            )
            self._session.add(document)
        else:
            document.product_type = product_type
            document.title = title
            document.module_content = module_content
            document.version = version
            document.content_hash = content_hash
            document.token_count = token_count
        await self._session.flush()
        return document, True
