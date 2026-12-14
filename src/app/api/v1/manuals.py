"""Authenticated super-admin endpoints for help-manual ingestion."""

import json
from collections.abc import AsyncIterator
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.api.deps import get_current_user, get_manual_ingestion_service, rate_limit_placeholder
from app.core.exceptions import AppError
from app.schemas.common import CurrentUser
from app.schemas.manual import ManualIngestRequest, ManualIngestResponse
from app.services.manual_ingestion_service import ManualIngestionService

logger = structlog.get_logger(__name__)

router = APIRouter(dependencies=[Depends(rate_limit_placeholder)])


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
