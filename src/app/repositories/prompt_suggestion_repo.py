"""Persistence for recently shown new-chat suggestions."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.prompt_suggestion_history import PromptSuggestionHistory


class PromptSuggestionRepository:
    """Read and update a per-user rolling window of suggestion IDs."""

    def __init__(self, session: AsyncSession) -> None:
        """Store the request-scoped database session."""
        self._session = session

    async def get_recent_ids(self, user_id: UUID) -> list[str]:
        """Return IDs shown in the user's recent suggestion responses."""
        result = await self._session.execute(
            select(PromptSuggestionHistory.recent_ids).where(
                PromptSuggestionHistory.user_id == user_id
            )
        )
        return list(result.scalar_one_or_none() or [])

    async def record(self, user_id: UUID, suggestion_ids: list[str], *, keep: int = 18) -> None:
        """Append shown IDs under a row lock and retain only the most recent unique IDs."""
        await self._session.execute(
            insert(PromptSuggestionHistory)
            .values(user_id=user_id, recent_ids=[])
            .on_conflict_do_nothing(index_elements=[PromptSuggestionHistory.user_id])
        )
        result = await self._session.execute(
            select(PromptSuggestionHistory)
            .where(PromptSuggestionHistory.user_id == user_id)
            .with_for_update()
        )
        history = result.scalar_one()
        combined = [*(history.recent_ids or []), *suggestion_ids]
        newest_first: list[str] = []
        for suggestion_id in reversed(combined):
            if suggestion_id not in newest_first:
                newest_first.append(suggestion_id)
            if len(newest_first) >= keep:
                break
        history.recent_ids = list(reversed(newest_first))
        await self._session.commit()
