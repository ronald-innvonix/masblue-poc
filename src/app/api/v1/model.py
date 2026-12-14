"""Super-admin CRUD endpoints for chat and embedding model configurations."""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, rate_limit_placeholder
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, UnauthorizedError
from app.db.session import get_db, get_public_db
from app.repositories.policy_repo import SUPER_ADMIN, PolicyRepository
from app.schemas.analytics import AIUsageAnalyticsResponse
from app.schemas.common import CurrentUser
from app.schemas.model import (
    ChatModelListResponse,
    ChatModelResponse,
    ModelCreateRequest,
    ModelUpdateRequest,
)
from app.services.chat_analytics_service import ChatAnalyticsService
from app.services.model_service import ModelService

router = APIRouter(dependencies=[Depends(rate_limit_placeholder)])


async def require_super_admin(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    public_session: Annotated[AsyncSession, Depends(get_public_db)],
) -> CurrentUser:
    """Restrict credential-bearing model settings to active super administrators."""
    try:
        database_user_id = UUID(user.database_user_id or user.user_id)
    except ValueError as exc:
        raise UnauthorizedError from exc
    identity = await PolicyRepository(public_session).get_user_identity(database_user_id)
    if identity is None:
        raise UnauthorizedError
    if identity.user_type != SUPER_ADMIN:
        raise AppError(
            "MODEL_ADMIN_REQUIRED",
            "Only an active super administrator can manage AI model settings",
            403,
        )
    return user


@router.get("/analytics", response_model=AIUsageAnalyticsResponse)
async def get_ai_analytics(
    _: Annotated[CurrentUser, Depends(require_super_admin)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> AIUsageAnalyticsResponse:
    """Return AI usage analytics to active super administrators only."""
    return await ChatAnalyticsService(session).get_usage()


@router.post("/models", response_model=ChatModelResponse, status_code=status.HTTP_201_CREATED)
async def create_model(
    payload: ModelCreateRequest,
    _: Annotated[CurrentUser, Depends(require_super_admin)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatModelResponse:
    """Create an inactive model configuration."""
    return await ModelService(session, settings).create_model(payload)


@router.get("/models", response_model=ChatModelListResponse)
async def list_models(
    _: Annotated[CurrentUser, Depends(require_super_admin)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    search: Annotated[str | None, Query(max_length=100)] = None,
    provider: Literal["openai", "gemini"] | None = None,
    type: Literal["embedding", "conversation"] | None = None,
    status_filter: Annotated[bool | None, Query(alias="status")] = None,
) -> ChatModelListResponse:
    """List models with pagination and optional name/provider/type/status filters."""
    return await ModelService(session, settings).list_models(
        page=page,
        page_size=page_size,
        search=search.strip() if search and search.strip() else None,
        provider=provider,
        model_type=type,
        status=status_filter,
    )


@router.patch("/models/{model_id}", response_model=ChatModelResponse)
async def update_model(
    model_id: UUID,
    payload: ModelUpdateRequest,
    _: Annotated[CurrentUser, Depends(require_super_admin)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatModelResponse:
    """Update only the optional provider base URL."""
    return await ModelService(session, settings).update_model(model_id, payload)


@router.delete("/models/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model(
    model_id: UUID,
    _: Annotated[CurrentUser, Depends(require_super_admin)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Delete an inactive model and its model-specific vector/status records."""
    await ModelService(session, settings).delete_model(model_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/models/{model_id}/status-toggle", response_model=ChatModelResponse)
async def toggle_model_status(
    model_id: UUID,
    _: Annotated[CurrentUser, Depends(require_super_admin)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatModelResponse:
    """Activate this model exclusively for its type or deactivate it."""
    return await ModelService(session, settings).toggle_status(model_id)
