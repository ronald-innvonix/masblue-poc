"""Manage chat/embedding model records and safe activation transitions."""

from datetime import UTC, datetime
from uuid import UUID

import structlog
from sqlalchemy import delete, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import AppError
from app.models.document_chunk import DocumentChunk
from app.models.document_vector_status import DocumentVectorStatus
from app.models.embedding_model import EmbeddingModel, EmbeddingModelType
from app.repositories.chunk_repo import ChunkRepository
from app.repositories.model_repo import ModelRepository
from app.schemas.model import (
    ChatModelListResponse,
    ChatModelResponse,
    ModelCreateRequest,
    ModelUpdateRequest,
)

logger = structlog.get_logger(__name__)
_PROVIDERS = {"openai", "gemini"}
_TYPES = {item.value for item in EmbeddingModelType}
_DISTANCE_METRICS = {"cosine", "euclidean", "inner_product"}
_MASKED_API_KEY = "••••••••••••"


class ModelService:
    """Apply validation, secret masking, and registry/index consistency rules."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self._session = session
        self._settings = settings
        self._models = ModelRepository(session)

    async def list_models(
        self,
        *,
        page: int,
        page_size: int,
        search: str | None,
        provider: str | None,
        model_type: str | None,
        status: bool | None,
    ) -> ChatModelListResponse:
        rows, total = await self._models.list_models(
            page=page,
            page_size=page_size,
            search=search,
            provider=provider,
            model_type=model_type,
            status=status,
        )
        return ChatModelListResponse(
            items=[self._response(row) for row in rows],
            page=page,
            page_size=page_size,
            total=total,
        )

    async def create_model(self, payload: ModelCreateRequest) -> ChatModelResponse:
        if payload.type == EmbeddingModelType.EMBEDDING.value and payload.dimensions is None:
            raise AppError(
                "EMBEDDING_DIMENSIONS_REQUIRED",
                "dimensions is required for embedding models",
                422,
            )
        model = EmbeddingModel(
            provider=payload.provider,
            type=EmbeddingModelType(payload.type),
            model_name=payload.model,
            dimensions=payload.dimensions,
            distance_metric=payload.distance_metric,
            api_key=payload.api_key.get_secret_value(),
            base_url=str(payload.base_url) if payload.base_url is not None else None,
            is_active=False,
            activated_at=None,
        )
        self._session.add(model)
        await self._session.commit()
        await self._session.refresh(model)
        return self._response(model)

    async def update_model(
        self,
        model_id: UUID,
        payload: ModelUpdateRequest,
    ) -> ChatModelResponse:
        model = await self._models.get(model_id, for_update=True)
        if model is None:
            raise AppError("MODEL_NOT_FOUND", "Chat model was not found", 404)

        base_url = str(payload.base_url) if payload.base_url is not None else None
        base_url_changed = self._normalize_base_url(model.base_url) != self._normalize_base_url(
            base_url
        )
        if (
            model.is_active
            and model.type == EmbeddingModelType.EMBEDDING
            and base_url_changed
        ):
            raise AppError(
                "ACTIVE_MODEL_MUST_BE_DISABLED",
                "Deactivate this embedding model before changing its base URL",
                409,
            )

        model.base_url = base_url
        if base_url_changed and model.type == EmbeddingModelType.EMBEDDING:
            await self._clear_embedding_data(model.id)
        await self._session.commit()
        await self._session.refresh(model)
        return self._response(model)

    async def delete_model(self, model_id: UUID) -> None:
        model = await self._models.get(model_id, for_update=True)
        if model is None:
            raise AppError("MODEL_NOT_FOUND", "Chat model was not found", 404)
        if model.is_active:
            raise AppError(
                "ACTIVE_MODEL_CANNOT_BE_DELETED",
                "Deactivate this model before deleting it",
                409,
            )
        if model.type == EmbeddingModelType.EMBEDDING:
            await self._clear_embedding_data(model.id)
        await self._models.delete(model)
        await self._session.commit()

    async def toggle_status(self, model_id: UUID) -> ChatModelResponse:
        # Serialize type-level transitions, then retain the partial unique index as
        # the final database-level guard against concurrent activations.
        model_hint = await self._models.get(model_id)
        if model_hint is None:
            raise AppError("MODEL_NOT_FOUND", "Chat model was not found", 404)
        if model_hint.type not in _TYPES:
            raise AppError("MODEL_CONFIGURATION_INVALID", "The model type is not supported", 409)
        await self._session.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:lock_name))"),
            {"lock_name": f"chat-model-type:{model_hint.type}"},
        )
        model = await self._models.get(model_id, for_update=True)
        if model is None:
            raise AppError("MODEL_NOT_FOUND", "Chat model was not found", 404)

        if model.is_active:
            model.is_active = False
            model.activated_at = None
            await self._session.commit()
            await self._session.refresh(model)
            return self._response(model)

        self._validate_activation(model)
        if model.type == EmbeddingModelType.EMBEDDING:
            await self._ensure_embedding_index(model)
        await self._models.deactivate_other_models(
            model_type=EmbeddingModelType(model.type),
            except_id=model.id,
        )
        await self._session.flush()
        model.is_active = True
        model.activated_at = datetime.now(UTC)
        await self._session.commit()
        await self._session.refresh(model)
        return self._response(model)

    @staticmethod
    def _response(model: EmbeddingModel) -> ChatModelResponse:
        return ChatModelResponse(
            id=model.id,
            provider=model.provider,
            type=model.type.value if model.type is not None else None,
            model=model.model_name,
            dimensions=model.dimensions,
            distance_metric=model.distance_metric,
            api_key=_MASKED_API_KEY if model.api_key else None,
            api_key_configured=bool(model.api_key),
            base_url=model.base_url,
            is_active=model.is_active,
        )

    @staticmethod
    def _normalize_base_url(value: str | None) -> str | None:
        """Treat a trailing slash as equivalent when detecting embedding changes."""
        return value.rstrip("/") if value else None

    @staticmethod
    def _validate_activation(model: EmbeddingModel) -> None:
        if model.provider not in _PROVIDERS:
            raise AppError(
                "MODEL_PROVIDER_INVALID",
                "Choose either the OpenAI or Gemini provider before activating this model",
                422,
            )
        if model.type not in _TYPES:
            raise AppError("MODEL_TYPE_INVALID", "Choose a valid model type before activation", 422)
        if not model.model_name or not model.model_name.strip():
            raise AppError("MODEL_NAME_REQUIRED", "Enter a model name before activation", 422)
        if not model.api_key or not model.api_key.strip():
            raise AppError(
                "MODEL_API_KEY_REQUIRED",
                "Add an API key before activating this model",
                422,
            )
        if model.distance_metric not in _DISTANCE_METRICS:
            raise AppError(
                "MODEL_DISTANCE_METRIC_INVALID",
                "Choose cosine, euclidean, or inner_product distance before activation",
                422,
            )
        if model.type == EmbeddingModelType.EMBEDDING:
            if model.dimensions is None:
                raise AppError(
                    "EMBEDDING_DIMENSIONS_REQUIRED",
                    "Set the embedding dimensions before activating this model",
                    422,
                )
            if not 1 <= model.dimensions <= 4000:
                raise AppError(
                    "EMBEDDING_DIMENSIONS_UNSUPPORTED",
                    "Embedding dimensions must be between 1 and 4,000 to use the configured "
                    "vector indexes",
                    422,
                )

    async def _ensure_embedding_index(self, model: EmbeddingModel) -> None:
        assert model.dimensions is not None
        if model.dimensions > 2000:
            try:
                halfvec_available = await self._session.scalar(
                    text("SELECT to_regtype('halfvec') IS NOT NULL")
                )
            except SQLAlchemyError as exc:
                await self._session.rollback()
                logger.error(
                    "embedding_index_capability_check_failed",
                    error_type=type(exc).__name__,
                )
                raise AppError(
                    "EMBEDDING_INDEX_UNAVAILABLE",
                    "Could not verify pgvector halfvec support; the model was not activated",
                    503,
                ) from exc
            if not halfvec_available:
                raise AppError(
                    "EMBEDDING_INDEX_UNAVAILABLE",
                    "This embedding size requires pgvector halfvec support (version 0.7.0 or "
                    "newer); the model was not activated",
                    409,
                )

        statement = ChunkRepository.hnsw_index_statement(
            schema=self._settings.db_schema,
            embedding_model_id=model.id,
            dimensions=model.dimensions,
            distance_metric=model.distance_metric or "cosine",
        )
        if statement is None:
            return
        try:
            await self._session.execute(text(statement))
        except SQLAlchemyError as exc:
            await self._session.rollback()
            logger.error("embedding_index_provision_failed", error_type=type(exc).__name__)
            raise AppError(
                "EMBEDDING_INDEX_PROVISION_FAILED",
                "The vector index could not be prepared, so the model was not activated. Check "
                "database index permissions and try again",
                503,
            ) from exc

    async def _clear_embedding_data(self, model_id: UUID) -> None:
        await self._session.execute(
            delete(DocumentChunk).where(DocumentChunk.embedding_model_id == model_id)
        )
        await self._session.execute(
            delete(DocumentVectorStatus).where(
                DocumentVectorStatus.embedding_model_id == model_id
            )
        )
        schema = self._settings.db_schema
        if not schema.replace("_", "").isalnum():
            raise AppError("INVALID_DATABASE_SCHEMA", "The model schema is invalid", 500)
        index_name = f"idx_doc_chunk_hnsw_{model_id.hex}"
        await self._session.execute(
            text(f'DROP INDEX IF EXISTS "{schema}"."{index_name}"')
        )

