"""Read-only usage analytics for the super-admin AI Chat page."""

from datetime import UTC, date, datetime, time, timedelta
from uuid import UUID

from sqlalchemy import Date, and_, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_chunk import DocumentChunk
from app.models.document_vector_status import DocumentVectorStatus
from app.models.embedding_model import EmbeddingModel, EmbeddingModelType
from app.models.message import Message
from app.repositories.model_repo import ModelRepository
from app.schemas.analytics import (
    ActiveAIModel,
    AIUsageAnalyticsResponse,
    DailyIntentUsage,
)


class ChatAnalyticsService:
    """Aggregate persisted response token usage and intent counts."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._models = ModelRepository(session)

    async def get_usage(self) -> AIUsageAnalyticsResponse:
        """Return lifetime token totals and daily help/personal responses this month."""
        now = datetime.now(UTC)
        month_start = datetime.combine(now.date().replace(day=1), time.min, tzinfo=UTC)
        next_day = datetime.combine(now.date() + timedelta(days=1), time.min, tzinfo=UTC)

        token_totals = await self._session.execute(
            select(
                func.coalesce(
                    func.coalesce(func.sum(Message.input_tokens), 0)
                    + func.coalesce(func.sum(Message.classification_input_tokens), 0),
                    0,
                ),
                func.coalesce(
                    func.coalesce(func.sum(Message.output_tokens), 0)
                    + func.coalesce(func.sum(Message.classification_output_tokens), 0),
                    0,
                ),
            ).where(Message.role == "assistant")
        )
        input_tokens, output_tokens = token_totals.one()
        total_input = int(input_tokens or 0)
        total_output = int(output_tokens or 0)

        embedding_model = await self._models.get_active_by_type(
            EmbeddingModelType.EMBEDDING
        )
        manual_documents_chunked = 0
        policy_documents_chunked = 0
        chunking_tokens_used = 0
        if embedding_model is not None:
            manual_documents_chunked = await self._count_ready_documents(
                "manual_document", embedding_model.id
            )
            policy_documents_chunked = await self._count_ready_documents(
                "policy_document", embedding_model.id
            )
            chunking_tokens_used = await self._count_ready_chunk_tokens(
                embedding_model.id
            )

        utc_day = cast(func.timezone("UTC", Message.created_at), Date)
        intent_counts = await self._session.execute(
            select(utc_day, Message.intent, func.count(Message.id))
            .where(
                Message.role == "assistant",
                Message.intent.in_(("help", "personal")),
                Message.created_at >= month_start,
                Message.created_at < next_day,
            )
            .group_by(utc_day, Message.intent)
        )
        counts: dict[tuple[date, str], int] = {
            (row_day, intent): int(count) for row_day, intent, count in intent_counts
        }

        today = now.date()
        current_month = [
            DailyIntentUsage(
                date=day,
                help_count=counts.get((day, "help"), 0),
                personal_count=counts.get((day, "personal"), 0),
            )
            for day in (
                date(today.year, today.month, 1) + timedelta(days=offset)
                for offset in range((today - date(today.year, today.month, 1)).days + 1)
            )
        ]

        conversation_model = await self._models.get_active_by_type(
            EmbeddingModelType.CONVERSATION
        )
        return AIUsageAnalyticsResponse(
            total_input_tokens=total_input,
            total_output_tokens=total_output,
            total_tokens=total_input + total_output,
            manual_documents_chunked=manual_documents_chunked,
            policy_documents_chunked=policy_documents_chunked,
            chunking_tokens_used=chunking_tokens_used,
            active_conversation_model=self._active_model(conversation_model),
            active_embedding_model=self._active_model(embedding_model),
            current_month=now.strftime("%Y-%m"),
            daily_intents=current_month,
        )

    async def _count_ready_documents(self, source_type: str, model_id: UUID) -> int:
        """Count distinct sources with ready status and at least one stored chunk."""
        result = await self._session.execute(
            select(func.count(func.distinct(DocumentVectorStatus.source_id)))
            .select_from(DocumentVectorStatus)
            .join(
                DocumentChunk,
                and_(
                    DocumentChunk.source_type == DocumentVectorStatus.source_type,
                    DocumentChunk.source_id == DocumentVectorStatus.source_id,
                    DocumentChunk.embedding_model_id
                    == DocumentVectorStatus.embedding_model_id,
                ),
            )
            .where(
                DocumentVectorStatus.source_type == source_type,
                DocumentVectorStatus.embedding_model_id == model_id,
                DocumentVectorStatus.status == "ready",
            )
        )
        return int(result.scalar_one() or 0)

    async def _count_ready_chunk_tokens(self, model_id: UUID) -> int:
        """Sum stored tokenizer counts for ready manual and policy document chunks."""
        result = await self._session.execute(
            select(func.coalesce(func.sum(DocumentChunk.token_count), 0))
            .select_from(DocumentChunk)
            .join(
                DocumentVectorStatus,
                and_(
                    DocumentVectorStatus.source_type == DocumentChunk.source_type,
                    DocumentVectorStatus.source_id == DocumentChunk.source_id,
                    DocumentVectorStatus.embedding_model_id
                    == DocumentChunk.embedding_model_id,
                ),
            )
            .where(
                DocumentChunk.embedding_model_id == model_id,
                DocumentChunk.source_type.in_(("manual_document", "policy_document")),
                DocumentVectorStatus.status == "ready",
            )
        )
        return int(result.scalar_one() or 0)

    @staticmethod
    def _active_model(model: EmbeddingModel | None) -> ActiveAIModel | None:
        if model is None:
            return None
        return ActiveAIModel(provider=model.provider, model=model.model_name)
