"""Conversation listing use cases."""

from app.repositories.conversation_repo import ConversationRepository
from app.schemas.chat import ConversationListItem, ConversationsResponse


class ConversationService:
    """Coordinate conversation listing for an authenticated user."""

    def __init__(self, conversations: ConversationRepository) -> None:
        """Store the repository used for conversation reads."""
        self._conversations = conversations

    async def list_for_user(self, user_id: str) -> ConversationsResponse:
        """Return owned conversations with their latest message timestamps."""
        rows = await self._conversations.list_for_user(user_id)
        return ConversationsResponse(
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
