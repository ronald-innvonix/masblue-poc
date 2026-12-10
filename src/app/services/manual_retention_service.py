"""Prune stale partial manual vectors and redundant embedding-model copies."""

import asyncio
from datetime import UTC, datetime, timedelta

import structlog
from sqlalchemy import delete, exists, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.core.config import Settings
from app.db.session import session_scope
from app.models.document_chunk import DocumentChunk
from app.models.document_vector_status import DocumentVectorStatus
from app.models.embedding_model import EmbeddingModel, EmbeddingModelType
from app.models.manual_document import ManualDocument
from app.repositories.manual_document_repo import ManualDocumentRepository

_CLEANUP_LOCK_ID = 730912840011
_CLEANUP_BATCH_SIZE = 100
logger = structlog.get_logger(__name__)


async def run_manual_retention_worker(settings: Settings) -> None:
    """Run retention cleanup periodically from the application lifespan."""
    interval = settings.manual_retention_cleanup_interval_hours * 60 * 60
    while True:
        try:
            async with session_scope() as session:
                summary = await cleanup_manual_vectors(session, settings)
            if any(
                int(value)
                for key, value in summary.items()
                if key != "skipped_locked" and isinstance(value, int)
            ):
                logger.info("manual_retention_cleanup_complete", **summary)
        except Exception as exc:
            logger.error(
                "manual_retention_cleanup_failed",
                error_type=type(exc).__name__,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
        await asyncio.sleep(interval)


async def cleanup_manual_vectors(
    session: AsyncSession,
    settings: Settings,
) -> dict[str, int | bool]:
    """Expire old partial vectors and remove superseded model copies safely."""
    now = datetime.now(UTC)
    partial_cutoff = now - timedelta(days=settings.manual_partial_vector_retention_days)
    text_cutoff = now - timedelta(days=settings.manual_extracted_text_retention_days)
    summary: dict[str, int | bool] = {
        "skipped_locked": False,
        "expired_sources": 0,
        "deleted_partial_chunks": 0,
        "purged_extractions": 0,
        "removed_old_model_chunks": 0,
        "removed_old_model_statuses": 0,
    }

    async with session.begin():
        acquired = await session.scalar(
            text("SELECT pg_try_advisory_xact_lock(:lock_id)"),
            {"lock_id": _CLEANUP_LOCK_ID},
        )
        if not acquired:
            summary["skipped_locked"] = True
            return summary

        stale_result = await session.execute(
            select(DocumentVectorStatus)
            .where(
                DocumentVectorStatus.source_type == "manual_document",
                DocumentVectorStatus.status.in_(("failed", "processing")),
                DocumentVectorStatus.last_progress_at < partial_cutoff,
            )
            .order_by(DocumentVectorStatus.last_progress_at)
            .limit(_CLEANUP_BATCH_SIZE)
            .with_for_update(skip_locked=True)
        )
        stale_statuses = list(stale_result.scalars().all())
        for status in stale_statuses:
            deleted = await session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.source_type == "manual_document",
                    DocumentChunk.source_id == status.source_id,
                    DocumentChunk.embedding_model_id == status.embedding_model_id,
                )
            )
            summary["deleted_partial_chunks"] = int(summary["deleted_partial_chunks"]) + max(
                deleted.rowcount or 0,
                0,
            )
            status.status = "expired"
            status.chunk_count = 0
            status.vectorized_at = None
            summary["expired_sources"] = int(summary["expired_sources"]) + 1

        await session.flush()

        text_storage = ManualDocument.module_content["text_storage"].as_string()
        expired_sources = await session.execute(
            select(DocumentVectorStatus.source_id)
            .join(ManualDocument, ManualDocument.id == DocumentVectorStatus.source_id)
            .where(
                DocumentVectorStatus.source_type == "manual_document",
                DocumentVectorStatus.status == "expired",
                DocumentVectorStatus.last_progress_at < text_cutoff,
                ManualDocument.module_content["source_format"].as_string() == "pdf",
                or_(text_storage.is_(None), text_storage != "purged"),
            )
            .distinct()
            .limit(_CLEANUP_BATCH_SIZE)
        )
        manuals = ManualDocumentRepository(session)
        for source_id in expired_sources.scalars().all():
            active_attempt = await session.scalar(
                select(DocumentVectorStatus.id)
                .where(
                    DocumentVectorStatus.source_type == "manual_document",
                    DocumentVectorStatus.source_id == source_id,
                    DocumentVectorStatus.status.in_(("failed", "processing")),
                )
                .limit(1)
            )
            if active_attempt is not None:
                continue
            document = await manuals.get_by_id(source_id)
            if document is None or document.module_content.get("source_format") != "pdf":
                continue
            if await manuals.purge_expired_pdf_page_text(source_id):
                summary["purged_extractions"] = int(summary["purged_extractions"]) + 1

        active_model_id = await session.scalar(
            select(EmbeddingModel.id).where(
                EmbeddingModel.type == EmbeddingModelType.EMBEDDING,
                EmbeddingModel.is_active.is_(True),
            )
        )
        if active_model_id is not None:
            old_status = aliased(DocumentVectorStatus)
            has_old_chunks = exists(
                select(DocumentChunk.id).where(
                    DocumentChunk.source_type == "manual_document",
                    DocumentChunk.source_id == DocumentVectorStatus.source_id,
                    DocumentChunk.embedding_model_id != active_model_id,
                )
            )
            has_old_statuses = exists(
                select(old_status.id).where(
                    old_status.source_type == "manual_document",
                    old_status.source_id == DocumentVectorStatus.source_id,
                    old_status.embedding_model_id != active_model_id,
                )
            )
            ready_sources = await session.execute(
                select(DocumentVectorStatus.source_id)
                .where(
                    DocumentVectorStatus.source_type == "manual_document",
                    DocumentVectorStatus.embedding_model_id == active_model_id,
                    DocumentVectorStatus.status == "ready",
                    or_(has_old_chunks, has_old_statuses),
                )
                .distinct()
                .limit(_CLEANUP_BATCH_SIZE)
            )
            for source_id in ready_sources.scalars().all():
                old_chunks = await session.execute(
                    delete(DocumentChunk).where(
                        DocumentChunk.source_type == "manual_document",
                        DocumentChunk.source_id == source_id,
                        DocumentChunk.embedding_model_id != active_model_id,
                    )
                )
                old_statuses = await session.execute(
                    delete(DocumentVectorStatus).where(
                        DocumentVectorStatus.source_type == "manual_document",
                        DocumentVectorStatus.source_id == source_id,
                        DocumentVectorStatus.embedding_model_id != active_model_id,
                    )
                )
                summary["removed_old_model_chunks"] = int(
                    summary["removed_old_model_chunks"]
                ) + max(old_chunks.rowcount or 0, 0)
                summary["removed_old_model_statuses"] = int(
                    summary["removed_old_model_statuses"]
                ) + max(old_statuses.rowcount or 0, 0)

    return summary
