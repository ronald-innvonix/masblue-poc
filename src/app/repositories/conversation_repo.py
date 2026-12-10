"""Async persistence operations for conversations."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.conversation import Conversation
from app.models.message import Message


class ConversationRepository:
    """Encapsulate database reads and writes for conversations."""

    def __init__(self, session: AsyncSession) -> None:
        """Store the request-scoped asynchronous database session."""
        self._session = session

    async def get_for_user(self, conversation_id: UUID, user_id: str) -> Conversation | None:
        """Fetch a conversation only when it belongs to the supplied user."""
        result = await self._session.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def list_for_user(
        self,
        user_id: str,
    ) -> list[tuple[Conversation, datetime | None]]:
        """List owned conversations with their latest message timestamps first."""
        last_conversed_at = func.max(Message.created_at).label("last_conversed_at")
        result = await self._session.execute(
            select(Conversation, last_conversed_at)
            .outerjoin(Message, Message.conversation_id == Conversation.id)
            .where(Conversation.user_id == user_id)
            .group_by(Conversation.id)
            .order_by(
                last_conversed_at.desc().nullslast(),
                Conversation.created_at.desc(),
                Conversation.id,
            )
        )
        return [(row[0], row[1]) for row in result.all()]

    async def add(self, conversation: Conversation) -> Conversation:
        """Add a conversation to the current transaction."""
        self._session.add(conversation)
        await self._session.flush()
        return conversation
