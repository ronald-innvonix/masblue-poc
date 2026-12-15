"""Authenticated super-admin endpoints for help-manual ingestion."""

import json
from collections.abc import AsyncIterator
from typing import Annotated, Literal
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    get_current_user,
    get_manual_ingestion_service,
    get_manual_query_service,
    rate_limit_placeholder,
)
from app.core.exceptions import AppError, UnauthorizedError
from app.db.session import get_public_db
from app.repositories.manual_document_repo import ManualDocumentAdminRecord
from app.repositories.policy_repo import SUPER_ADMIN, PolicyRepository
from app.schemas.common import CurrentUser
from app.schemas.manual import (
    ManualDocumentDetailResponse,
    ManualDocumentListItem,
    ManualDocumentListResponse,
    ManualIndexStatus,
    ManualIngestRequest,
    ManualIngestResponse,
)
from app.services.manual_ingestion_service import ManualIngestionService
from app.services.manual_query_service import ManualQueryService

logger = structlog.get_logger(__name__)

router = APIRouter(dependencies=[Depends(rate_limit_placeholder)])


async def require_manual_super_admin(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    public_session: Annotated[AsyncSession, Depends(get_public_db)],
) -> CurrentUser:
    """Require an active super administrator for manual management endpoints."""
    try:
        database_user_id = UUID(user.database_user_id or user.user_id)
    except ValueError as exc:
        raise UnauthorizedError from exc
    identity = await PolicyRepository(public_session).get_user_identity(database_user_id)
    if identity is None:
        raise UnauthorizedError
    if identity.user_type != SUPER_ADMIN:
        raise AppError(
            "MANUAL_ADMIN_REQUIRED",
            "Only an active super administrator can manage manuals",
            403,
        )
    return user


def _manual_list_item(record: ManualDocumentAdminRecord) -> ManualDocumentListItem:
    """Map a repository projection to the public manual summary schema."""
    return ManualDocumentListItem(
        id=record.id,
        flow_key=record.flow_key,
        product_type=record.product_type,
        title=record.title,
        version=record.version,
        token_count=record.token_count,
        status=record.status,  # type: ignore[arg-type]
        created_at=record.created_at,
    )


@router.get("", response_model=ManualDocumentListResponse)
async def list_manual_documents(
    user: Annotated[CurrentUser, Depends(require_manual_super_admin)],
    service: Annotated[ManualQueryService, Depends(get_manual_query_service)],
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    search: Annotated[str | None, Query(max_length=200)] = None,
    version: Annotated[str | None, Query(max_length=20)] = None,
    status: Annotated[ManualIndexStatus | None, Query()] = None,
) -> ManualDocumentListResponse:
    """Return a filtered page of help manuals for an active super administrator."""
    records, total = await service.list_documents(
        page=page,
        page_size=page_size,
        search=search.strip() if search and search.strip() else None,
        version=version.strip() if version and version.strip() else None,
        status=status,
    )
    return ManualDocumentListResponse(
        items=[_manual_list_item(record) for record in records],
        page=page,
        page_size=page_size,
        total=total,
    )


@router.get("/{document_id}", response_model=ManualDocumentDetailResponse)
async def get_manual_document(
    user: Annotated[CurrentUser, Depends(require_manual_super_admin)],
    document_id: UUID,
    service: Annotated[ManualQueryService, Depends(get_manual_query_service)],
) -> ManualDocumentDetailResponse:
    """Return manual metadata and active-model chunking progress details."""
    detail = await service.get_document(document_id)
    document = detail.document
    return ManualDocumentDetailResponse(
        id=document.id,
        flow_key=document.flow_key,
        product_type=document.product_type,
        title=document.title,
        version=document.version,
        token_count=document.token_count,
        status=detail.status,  # type: ignore[arg-type]
        created_at=document.created_at,
        chunk_count=detail.chunk_count,
        vectorized_at=detail.vectorized_at,
        last_progress_at=detail.last_progress_at,
    )


@router.post("", response_model=ManualIngestResponse)
async def ingest_manual_json(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    payload: ManualIngestRequest,
    service: Annotated[ManualIngestionService, Depends(get_manual_ingestion_service)],
) -> ManualIngestResponse:
    """Create or update a structured manual and index it for help retrieval."""
    try:
        document_id, result_status = await service.ingest_json(
            user_id=user.database_user_id or user.user_id,
            flow_key=payload.flow_key,
            product_type=payload.product_type,
            title=payload.title,
            module_content=payload.module_content,
            version=payload.version,
        )
    finally:
        await service.close()
    return ManualIngestResponse(document_id=document_id, status=result_status)


@router.post("/pdf")
async def ingest_manual_pdf(
    request: Request,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ManualIngestionService, Depends(get_manual_ingestion_service)],
    file: Annotated[UploadFile, File()],
    flow_key: Annotated[str, Form(min_length=1, max_length=100)],
    product_type: Annotated[str, Form(min_length=1, max_length=50)],
    title: Annotated[str, Form(min_length=1, max_length=255)],
    version: Annotated[str, Form(max_length=20)] = "1.0",
) -> StreamingResponse:
    """Upload and index a PDF manual while streaming detailed progress events."""
    for field_name, value in (
        ("flow_key", flow_key),
        ("product_type", product_type),
        ("title", title),
        ("version", version),
    ):
        if not value.strip():
            raise AppError("VALIDATION_ERROR", f"{field_name} must not be blank", 422)

    pdf_bytes = await file.read(30 * 1024 * 1024 + 1)

    async def event_stream() -> AsyncIterator[str]:
        request_id = str(getattr(request.state, "request_id", "unknown"))
        try:
            async for event in service.ingest_pdf_events(
                user_id=user.database_user_id or user.user_id,
                flow_key=flow_key,
                product_type=product_type,
                title=title,
                version=version,
                filename=file.filename or "manual.pdf",
                pdf_bytes=pdf_bytes,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except AppError as exc:
            yield (
                "data: "
                + json.dumps(
                    {
                        "type": "error",
                        "error": {"code": exc.code, "message": exc.message},
                    }
                )
                + "\n\n"
            )
        except Exception as exc:
            logger.error(
                "manual_pdf_ingestion_failed",
                request_id=request_id,
                exception_type=type(exc).__name__,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
            yield (
                "data: "
                + json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "code": "MANUAL_INGESTION_FAILED",
                            "message": "PDF ingestion failed; committed chunks can be resumed.",
                        },
                    }
                )
                + "\n\n"
            )
        finally:
            await service.close()
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
