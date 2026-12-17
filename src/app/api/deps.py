"""FastAPI dependencies for auth, services, and repositories."""

from dataclasses import replace
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import ServiceConfigurationError, UnauthorizedError
from app.core.security import decode_access_token
from app.db.session import get_db, get_public_db
from app.llm.base import LLMProvider
from app.llm.factory import LLMFactory, ResolvedLLM
from app.models.embedding_model import EmbeddingModelType
from app.repositories.chunk_repo import ChunkRepository
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.health_repo import HealthRepository
from app.repositories.manual_document_repo import ManualDocumentRepository
from app.repositories.message_repo import MessageRepository
from app.repositories.model_repo import ModelRepository
from app.repositories.policy_repo import PolicyRepository
from app.repositories.product_quote_repo import ProductQuoteRepository
from app.repositories.vector_status_repo import VectorStatusRepository
from app.schemas.common import CurrentUser
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService
from app.services.embedding_service import EmbeddingService
from app.services.health_service import HealthService
from app.services.manual_ingestion_service import ManualIngestionService
from app.services.manual_query_service import ManualQueryService
from app.services.rag_service import RagService

bearer_scheme = HTTPBearer(auto_error=False)

_ProviderCacheKey = tuple[str, str | None, str | None, str, float, int | None, float]
_chat_llm_cache: dict[_ProviderCacheKey, ResolvedLLM] = {}
_intent_llm_cache: dict[_ProviderCacheKey, ResolvedLLM] = {}


def _chat_cache_key(settings: Settings) -> _ProviderCacheKey:
    """Build a cache key for the configured chat LLM client."""
    return (
        settings.llm_provider,
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        settings.llm_temperature,
        settings.llm_max_tokens,
        settings.llm_timeout_seconds,
    )


def _intent_cache_key(settings: Settings) -> _ProviderCacheKey:
    """Build a cache key for the configured intent-classification LLM client."""
    return (
        settings.intent_llm_provider or settings.llm_provider,
        settings.intent_llm_base_url or settings.llm_base_url,
        settings.intent_llm_api_key or settings.llm_api_key,
        settings.intent_llm_model or settings.llm_model,
        settings.intent_llm_temperature,
        settings.intent_llm_max_tokens,
        settings.intent_llm_timeout_seconds or settings.llm_timeout_seconds,
    )


async def dispose_llm_clients() -> None:
    """Close cached LLM provider clients during application shutdown."""
    cached = [*_chat_llm_cache.values(), *_intent_llm_cache.values()]
    _chat_llm_cache.clear()
    _intent_llm_cache.clear()
    for resolved in cached:
        await resolved.provider.close()


async def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
    settings: Annotated[Settings, Depends(get_settings)],
) -> CurrentUser:
    """Validate the bearer token and return the authenticated app user."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError
    return decode_access_token(credentials.credentials, settings)


def get_chat_llm(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ResolvedLLM:
    """Provide the configured chat LLM provider and ModelConfig."""
    key = _chat_cache_key(settings)
    resolved = _chat_llm_cache.get(key)
    if resolved is None:
        resolved = LLMFactory.get_chat_llm(settings)
        _chat_llm_cache[key] = resolved
    return resolved


def get_intent_llm(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ResolvedLLM:
    """Provide the configured intent-classification LLM provider and ModelConfig."""
    key = _intent_cache_key(settings)
    resolved = _intent_llm_cache.get(key)
    if resolved is None:
        resolved = LLMFactory.get_intent_llm(settings)
        _intent_llm_cache[key] = resolved
    return resolved


def get_llm_provider(
    resolved: Annotated[ResolvedLLM, Depends(get_chat_llm)],
) -> LLMProvider:
    """Provide the configured primary LLMProvider instance."""
    return resolved.provider


def _resolve_intent_model(settings: Settings, chat_model: ResolvedLLM) -> ResolvedLLM:
    """Use explicit intent-provider settings or the active chat model for classification."""
    if any(
        (
            settings.intent_llm_provider,
            settings.intent_llm_base_url,
            settings.intent_llm_api_key,
            settings.intent_llm_model,
        )
    ):
        return get_intent_llm(settings)

    return ResolvedLLM(
        provider=chat_model.provider,
        config=replace(
            chat_model.config,
            temperature=settings.intent_llm_temperature,
            max_tokens=settings.intent_llm_max_tokens or 16,
            timeout_seconds=settings.intent_llm_timeout_seconds
            or chat_model.config.timeout_seconds,
        ),
        provider_name=chat_model.provider_name,
        base_url=chat_model.base_url,
    )


async def get_chat_service(
    session: Annotated[AsyncSession, Depends(get_db)],
    public_session: Annotated[AsyncSession, Depends(get_public_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatService:
    """Use the active conversation model when configured, otherwise use env settings."""
    model = await ModelRepository(session).get_active_by_type(EmbeddingModelType.CONVERSATION)
    model_id = model.id if model is not None else None
    if model is None:
        resolved = get_chat_llm(settings)
    else:
        if not model.provider or not model.model_name:
            raise ServiceConfigurationError
        key: _ProviderCacheKey = (
            model.provider,
            model.base_url,
            model.api_key,
            model.model_name,
            settings.llm_temperature,
            settings.llm_max_tokens,
            settings.llm_timeout_seconds,
        )
        cached = _chat_llm_cache.get(key)
        if cached is None:
            resolved = LLMFactory.get_chat_llm_from_registry(
                settings,
                provider_name=model.provider,
                api_key=model.api_key,
                base_url=model.base_url,
                model=model.model_name,
            )
            _chat_llm_cache[key] = resolved
        else:
            resolved = cached

    intent_resolved = _resolve_intent_model(settings, resolved)

    rag_service: RagService | None = None
    embedding_model = await ModelRepository(session).get_active_by_type(
        EmbeddingModelType.EMBEDDING
    )
    if embedding_model is not None:
        rag_service = RagService(
            session=session,
            embedding=EmbeddingService(embedding_model),
            policies=PolicyRepository(public_session),
            products=ProductQuoteRepository(public_session),
            chunks=ChunkRepository(session),
            manuals=ManualDocumentRepository(session),
            statuses=VectorStatusRepository(session),
            settings=settings,
            vision_provider=resolved.provider,
            vision_config=resolved.config,
        )

    return ChatService(
        resolved.provider,
        resolved.config,
        model_id,
        session,
        ConversationRepository(session),
        MessageRepository(session),
        rag=rag_service,
        intent_provider=intent_resolved.provider,
        intent_config=intent_resolved.config,
        max_input_tokens=settings.chat_max_input_tokens,
        max_output_tokens=settings.chat_max_output_tokens,
    )


async def get_conversation_service(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> ConversationService:
    """Provide the use case for listing the authenticated user's conversations."""
    return ConversationService(ConversationRepository(session))


async def get_manual_ingestion_service(
    session: Annotated[AsyncSession, Depends(get_db)],
    public_session: Annotated[AsyncSession, Depends(get_public_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ManualIngestionService:
    """Construct the super-admin manual-ingestion use case from active models."""
    embedding_model = await ModelRepository(session).get_active_by_type(
        EmbeddingModelType.EMBEDDING
    )
    if embedding_model is None:
        raise ServiceConfigurationError
    conversation_model = await ModelRepository(session).get_active_by_type(
        EmbeddingModelType.CONVERSATION
    )
    if conversation_model is None:
        resolved = get_chat_llm(settings)
    else:
        if not conversation_model.provider or not conversation_model.model_name:
            raise ServiceConfigurationError
        key: _ProviderCacheKey = (
            conversation_model.provider,
            conversation_model.base_url,
            conversation_model.api_key,
            conversation_model.model_name,
            settings.llm_temperature,
            settings.llm_max_tokens,
            settings.llm_timeout_seconds,
        )
        cached = _chat_llm_cache.get(key)
        if cached is None:
            resolved = LLMFactory.get_chat_llm_from_registry(
                settings,
                provider_name=conversation_model.provider,
                api_key=conversation_model.api_key,
                base_url=conversation_model.base_url,
                model=conversation_model.model_name,
            )
            _chat_llm_cache[key] = resolved
        else:
            resolved = cached
    return ManualIngestionService(
        session=session,
        manuals=ManualDocumentRepository(session),
        chunks=ChunkRepository(session),
        statuses=VectorStatusRepository(session),
        policies=PolicyRepository(public_session),
        embedding=EmbeddingService(embedding_model),
        vision_provider=resolved.provider,
        vision_config=resolved.config,
    )


async def get_manual_query_service(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> ManualQueryService:
    """Construct the read-only manual administration query service."""
    return ManualQueryService(
        manuals=ManualDocumentRepository(session),
        models=ModelRepository(session),
        statuses=VectorStatusRepository(session),
    )


async def get_health_service(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> HealthService:
    """Construct the readiness service with a repository-backed DB check."""
    return HealthService(HealthRepository(session))


async def rate_limit_placeholder(
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Reserve a dependency slot for a shared rate limiter without false enforcement."""
    # TODO(phase-2): Add Redis-backed rate limiting and cache shared state.
    _ = settings.rate_limit_per_minute
