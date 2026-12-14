"""Async persistence operations for conversations."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import func, or_, select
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
        *,
        offset: int,
        limit: int,
        search: str | None = None,
    ) -> tuple[list[tuple[Conversation, datetime | None]], int]:
        """Return one page of owned conversations, searched and ordered by activity."""
        last_conversed_at = func.max(Message.created_at).label("last_conversed_at")
        filters = [Conversation.user_id == user_id]
        if search:
            escaped_search = search.replace("!", "!!").replace("%", "!%").replace("_", "!_")
            pattern = f"%{escaped_search}%"
            matching_messages = (
                select(1)
                .select_from(Message)
                .where(
                    Message.conversation_id == Conversation.id,
                    Message.content.ilike(pattern, escape="!"),
                )
                .correlate(Conversation)
                .exists()
            )
            filters.append(
                or_(
                    Conversation.title.ilike(pattern, escape="!"),
                    matching_messages,
                )
            )
        result = await self._session.execute(
            select(Conversation, last_conversed_at)
            .outerjoin(Message, Message.conversation_id == Conversation.id)
            .where(*filters)
            .group_by(Conversation.id)
            .order_by(
                last_conversed_at.desc().nullslast(),
                Conversation.created_at.desc(),
                Conversation.id,
            )
            .offset(offset)
            .limit(limit)
        )
        count_result = await self._session.execute(
            select(func.count()).select_from(Conversation).where(*filters)
        )
        return [(row[0], row[1]) for row in result.all()], int(count_result.scalar_one())

    async def add(self, conversation: Conversation) -> Conversation:
        """Add a conversation to the current transaction."""
        self._session.add(conversation)
        await self._session.flush()
        return conversation
