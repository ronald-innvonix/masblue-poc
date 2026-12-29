"""Authenticated chat and server-sent event endpoints."""

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    get_chat_service,
    get_conversation_service,
    get_current_user,
    get_manual_query_service,
    rate_limit_placeholder,
)
from app.core.exceptions import AppError, UnauthorizedError
from app.db.session import get_db, get_public_db
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.message_repo import MessageRepository
from app.repositories.policy_repo import PolicyRepository
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ConversationMessagesResponse,
    ConversationsResponse,
    MessageItem,
    PromptSuggestionsResponse,
)
from app.schemas.common import CurrentUser
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService
from app.services.manual_query_service import ManualQueryService

logger = structlog.get_logger(__name__)

router = APIRouter(
    dependencies=[Depends(rate_limit_placeholder)],
)


async def get_verified_chat_user(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    public_session: Annotated[AsyncSession, Depends(get_public_db)],
) -> CurrentUser:
    """Resolve the stable owner UUID and ensure it belongs to an active public user."""
    try:
        public_user_id = UUID(user.database_user_id or user.user_id)
    except ValueError as exc:
        raise UnauthorizedError from exc

    identity = await PolicyRepository(public_session).get_user_identity(public_user_id)
    if identity is None:
        raise UnauthorizedError

    stable_user_id = str(public_user_id)
    return CurrentUser(
        user_id=stable_user_id,
        claims=user.claims,
        database_user_id=stable_user_id,
        user_type=identity.user_type,
    )


@router.get("/sources/manuals/{document_id}")
async def open_manual_source(
    document_id: UUID,
    _user: Annotated[CurrentUser, Depends(get_verified_chat_user)],
    service: Annotated[ManualQueryService, Depends(get_manual_query_service)],
) -> Response:
    """Open an authenticated published manual as its original PDF or structured JSON."""
    document = await service.get_published_source(document_id)
    source_format = document.module_content.get("source_format")
    if source_format == "pdf":
        if document.source_file is None:
            raise AppError(
                "MANUAL_SOURCE_UNAVAILABLE",
                "The original PDF is unavailable. Re-upload this manual to enable its source link.",
                410,
            )
        filename = str(document.module_content.get("source_filename") or "manual.pdf")
        safe_filename = filename.replace("\r", "").replace("\n", "").replace('"', "")
        return Response(
            content=document.source_file,
            media_type="application/pdf",
            headers={
                "Content-Disposition": (
                    f"inline; filename=\"manual.pdf\"; filename*=UTF-8''{quote(safe_filename)}"
                ),
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )
    return Response(
        content=json.dumps(
            {
                "document_id": str(document.id),
                "title": document.title,
                "flow_key": document.flow_key,
                "version": document.version,
                "source_format": "structured_manual",
                "content": document.module_content,
            },
            ensure_ascii=False,
        ),
        media_type="application/json",
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/conversations", response_model=ConversationsResponse)
async def get_conversations(
    user: Annotated[CurrentUser, Depends(get_verified_chat_user)],
    service: Annotated[ConversationService, Depends(get_conversation_service)],
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    search: Annotated[str | None, Query(max_length=200)] = None,
) -> ConversationsResponse:
    """Return a paginated, searchable list of the authenticated user's conversations."""
    response = await service.list_for_user(
        user.user_id,
        page=page,
        page_size=page_size,
        search=search.strip() if search and search.strip() else None,
    )
    return response.model_copy(
        update={
            "conversations": [
                item.model_copy(
                    update={
                        "title": (
                            ChatService.sanitize_public_answer(item.title, [])
                            if item.title
                            else None
                        )
                    }
                )
                for item in response.conversations
            ]
        }
    )


@router.get("/suggestions", response_model=PromptSuggestionsResponse)
async def get_prompt_suggestions(
    user: Annotated[CurrentUser, Depends(get_verified_chat_user)],
    service: Annotated[ChatService, Depends(get_chat_service)],
    public_session: Annotated[AsyncSession, Depends(get_public_db)],
    response: Response,
) -> PromptSuggestionsResponse:
    """Generate new-chat prompts from the verified role and its authorized data scope."""
    user_id = UUID(user.user_id)
    policies = PolicyRepository(public_session)
    identity = await policies.get_user_identity(user_id)
    if identity is None:
        raise UnauthorizedError

    accessible = await policies.find_allowed_policies(
        user_id=user_id,
        user_type=identity.user_type,
        limit=1,
    )
    now = datetime.now(UTC)
    next_expiring = await policies.find_allowed_policies(
        user_id=user_id,
        user_type=identity.user_type,
        active_only=True,
        expiry_first=True,
        expiry_after=now,
        limit=1,
    )
    expiry_window = "none"
    if next_expiring and next_expiring[0].expiry_date is not None:
        days_until_expiry = (next_expiring[0].expiry_date.date() - now.date()).days
        if days_until_expiry <= 30:
            expiry_window = "within_30_days"
        elif days_until_expiry <= 90:
            expiry_window = "within_90_days"
        else:
            expiry_window = "over_90_days"

    suggestions = await service.generate_suggested_prompts(
        user_id,
        identity.user_type,
        {
            "has_accessible_policies": bool(accessible),
            "has_active_policy_expiring": bool(next_expiring),
            "nearest_active_policy_expiry_window": expiry_window,
        },
    )
    response.headers["Cache-Control"] = "no-store"
    return PromptSuggestionsResponse(suggestions=suggestions)


@router.get("/{conversation_id}/messages", response_model=ConversationMessagesResponse)
async def get_conversation_messages(
    conversation_id: UUID,
    user: Annotated[CurrentUser, Depends(get_verified_chat_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ConversationMessagesResponse:
    """Return an authenticated user's newest message page in chronological order."""
    conversation = await ConversationRepository(session).get_for_user(
        conversation_id,
        user.user_id,
    )
    if conversation is None:
        raise AppError("CONVERSATION_NOT_FOUND", "Conversation not found", 404)

    messages, total = await MessageRepository(session).list_page_for_conversation(
        conversation_id,
        offset=(page - 1) * page_size,
        limit=page_size,
    )
    public_messages = []
    for item in messages:
        public_messages.append(
            MessageItem.model_validate(item).model_copy(
                update={
                    "content": (
                        ChatService.sanitize_public_answer(item.content, item.citations)
                        if item.role == "assistant"
                        else item.content
                    ),
                    "suggestions": [
                        ChatService.sanitize_public_answer(suggestion, item.citations)
                        for suggestion in (item.suggestions or [])
                    ],
                    "citations": ChatService.sanitize_public_citations(item.citations),
                }
            )
        )
    return ConversationMessagesResponse(
        conversation_id=conversation_id,
        page=page,
        page_size=page_size,
        total=total,
        messages=public_messages,
    )


@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    user: Annotated[CurrentUser, Depends(get_verified_chat_user)],
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    """Return an assistant reply for an authenticated request."""
    conversation_id, answer, intent, citations, suggestions = await service.generate_reply(
        payload.message,
        user,
        payload.conversation_id,
        revision_id=payload.revision_id,
        revision_label=payload.revision_label,
    )
    return ChatResponse(
        conversation_id=conversation_id,
        message=answer,
        suggestions=suggestions,
        intent=intent,
        citations=ChatService.sanitize_public_citations(citations),
    )


@router.post("/stream")
async def stream_chat(
    request: Request,
    payload: ChatRequest,
    user: Annotated[CurrentUser, Depends(get_verified_chat_user)],
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> StreamingResponse:
    """Stream assistant tokens using the browser-compatible SSE format."""
    request_id = str(getattr(request.state, "request_id", "unknown"))

    async def event_stream() -> AsyncIterator[str]:
        """Encode provider token chunks as SSE data frames."""
        try:
            async for event in service.stream_reply(
                payload.message,
                user,
                payload.conversation_id,
                revision_id=payload.revision_id,
                revision_label=payload.revision_label,
            ):
                if "conversation_id" in event:
                    event["content_format"] = "markdown"
                yield f"data: {json.dumps(event)}\n\n"
        except AppError as exc:
            unexpected_cause_types: list[str] = []
            unexpected_cause: BaseException | None = exc
            unexpected_seen: set[int] = set()
            while unexpected_cause is not None and id(unexpected_cause) not in unexpected_seen:
                unexpected_cause_types.append(type(unexpected_cause).__name__)
                unexpected_seen.add(id(unexpected_cause))
                unexpected_cause = unexpected_cause.__cause__ or unexpected_cause.__context__
            reason = (
                "provider_rate_limit"
                if "RateLimitError" in unexpected_cause_types
                else exc.code.lower()
            )
            error_payload = {
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "reason": reason,
                    "error_type": type(exc).__name__,
                    "cause_types": unexpected_cause_types,
                    "request_id": request_id,
                }
            }
            yield f"data: {json.dumps(error_payload)}\n\n"
        except Exception as exc:
            logger.error(
                "stream_unhandled_exception",
                request_id=request_id,
                exception_type=type(exc).__name__,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
            cause_types: list[str] = []
            cause: BaseException | None = exc
            seen: set[int] = set()
            while cause is not None and id(cause) not in seen:
                cause_types.append(type(cause).__name__)
                seen.add(id(cause))
                cause = cause.__cause__ or cause.__context__
            reason = (
                "database_operation_failed"
                if type(exc).__module__.startswith("sqlalchemy")
                else "unexpected_service_error"
            )
            error_payload = {
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected error occurred",
                    "reason": reason,
                    "error_type": type(exc).__name__,
                    "cause_types": cause_types,
                    "request_id": request_id,
                }
            }
            yield f"data: {json.dumps(error_payload)}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    # Disable proxy buffering so clients can paint each chunk as it arrives.
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
