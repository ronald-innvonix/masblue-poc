"""Chat endpoint request and response models."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    """Input for a single chat turn."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=20_000)
    conversation_id: UUID | None = None
    revision_id: UUID | None = None
    revision_label: str | None = Field(default=None, max_length=100)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only messages while preserving submitted text."""
        if not value.strip():
            raise ValueError("message must not be blank")
        return value

    @field_validator("revision_label")
    @classmethod
    def revision_label_must_not_be_blank(cls, value: str | None) -> str | None:
        """Reject a supplied revision label that contains only whitespace."""
        if value is not None and not value.strip():
            raise ValueError("revision_label must not be blank")
        return value


class ChatResponse(BaseModel):
    """Return a Markdown assistant reply and its grounded follow-up prompts."""

    conversation_id: UUID | None
    message: str
    suggestions: list[str] = Field(default_factory=list)
    content_format: Literal["markdown"] = "markdown"
    intent: str | None = None
    citations: list[dict[str, Any]] | None = None


class PromptSuggestionsResponse(BaseModel):
    """Three role-aware prompts for starting a new chat."""

    suggestions: list[str] = Field(min_length=3, max_length=3)


class MessageItem(BaseModel):
    """A persisted message returned by the conversation history API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    role: str
    content: str
    thinking_steps: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    citations: list[dict[str, Any]] | None
    intent: str | None
    input_tokens: int | None
    output_tokens: int | None
    classification_input_tokens: int | None
    classification_output_tokens: int | None
    created_at: datetime


class ConversationMessagesResponse(BaseModel):
    """A newest-first page of conversation history, chronological within each page."""

    conversation_id: UUID
    page: int
    page_size: int
    total: int
    messages: list[MessageItem]


class ConversationListItem(BaseModel):
    """Conversation summary for the authenticated user's conversation list."""

    id: UUID
    title: str | None
    created_at: datetime
    last_conversed_at: datetime | None


class ConversationsResponse(BaseModel):
    """A searchable, paginated list of conversations owned by the authenticated user."""

    page: int
    page_size: int
    total: int
    conversations: list[ConversationListItem]
