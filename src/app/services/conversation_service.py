"""Conversation listing use cases."""

from app.repositories.conversation_repo import ConversationRepository
from app.schemas.chat import ConversationListItem, ConversationsResponse


class ConversationService:
    """Coordinate conversation listing for an authenticated user."""

    def __init__(self, conversations: ConversationRepository) -> None:
        """Store the repository used for conversation reads."""
        self._conversations = conversations

    async def list_for_user(
        self,
        user_id: str,
        *,
        page: int,
        page_size: int,
        search: str | None,
    ) -> ConversationsResponse:
        """Return one owned conversation page filtered by title or message text."""
        rows, total = await self._conversations.list_for_user(
            user_id,
            offset=(page - 1) * page_size,
            limit=page_size,
            search=search,
        )
        return ConversationsResponse(
            page=page,
            page_size=page_size,
            total=total,
            conversations=[
                ConversationListItem(
                    id=conversation.id,
                    title=conversation.title,
                    created_at=conversation.created_at,
                    last_conversed_at=last_conversed_at,
                )
                for conversation, last_conversed_at in rows
            ],
        )
