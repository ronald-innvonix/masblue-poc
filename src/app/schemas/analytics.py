"""Super-admin AI usage analytics response contracts."""

from datetime import date

from pydantic import BaseModel


class ActiveAIModel(BaseModel):
    """Safe public details for an active model; never include its API key."""

    provider: str | None
    model: str | None


class DailyIntentUsage(BaseModel):
    """Assistant response counts by intent for a UTC calendar day."""

    date: date
    help_count: int
    personal_count: int


class AIUsageAnalyticsResponse(BaseModel):
    """AI usage totals and the current month's daily intent activity."""

    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    manual_documents_chunked: int
    policy_documents_chunked: int
    chunking_tokens_used: int
    active_conversation_model: ActiveAIModel | None
    active_embedding_model: ActiveAIModel | None
    current_month: str
    daily_intents: list[DailyIntentUsage]
