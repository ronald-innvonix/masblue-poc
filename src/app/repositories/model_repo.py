"""Database queries for chat and embedding model configurations."""

from uuid import UUID

from sqlalchemy import ColumnElement, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.embedding_model import EmbeddingModel, EmbeddingModelType


class ModelRepository:
    """Encapsulate model registry reads and writes."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_active_by_type(self, model_type: EmbeddingModelType) -> EmbeddingModel | None:
        """Return the active registry entry for a model purpose, if configured."""
        result = await self._session.execute(
            select(EmbeddingModel).where(
                EmbeddingModel.type == model_type,
                EmbeddingModel.is_active.is_(True),
            )
        )
        return result.scalar_one_or_none()

    async def list_models(
        self,
        *,
        page: int,
        page_size: int,
        search: str | None,
        provider: str | None,
        model_type: str | None,
        status: bool | None,
    ) -> tuple[list[EmbeddingModel], int]:
        """Return filtered model rows and the matching record count."""
        query = select(EmbeddingModel)
        count_query = select(func.count()).select_from(EmbeddingModel)
        predicates: list[ColumnElement[bool]] = []
        if search:
            escaped = search.replace("!", "!!").replace("%", "!%").replace("_", "!_")
            predicates.append(EmbeddingModel.model_name.ilike(f"%{escaped}%", escape="!"))
        if provider:
            predicates.append(EmbeddingModel.provider == provider)
        if model_type:
            predicates.append(EmbeddingModel.type == model_type)
        if status is not None:
            predicates.append(EmbeddingModel.is_active.is_(status))
        if predicates:
            query = query.where(*predicates)
            count_query = count_query.where(*predicates)

        total = int((await self._session.execute(count_query)).scalar_one())
        result = await self._session.execute(
            query.order_by(EmbeddingModel.type, EmbeddingModel.model_name, EmbeddingModel.id)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(result.scalars().all()), total

    async def get(self, model_id: UUID, *, for_update: bool = False) -> EmbeddingModel | None:
        """Fetch a registry row, optionally locking it for a state transition."""
        query = select(EmbeddingModel).where(EmbeddingModel.id == model_id)
        if for_update:
            query = query.with_for_update()
        return (await self._session.execute(query)).scalar_one_or_none()

    async def deactivate_other_models(
        self,
        *,
        model_type: EmbeddingModelType,
        except_id: UUID,
    ) -> None:
        """Deactivate the existing active model before its replacement is enabled."""
        await self._session.execute(
            update(EmbeddingModel)
            .where(
                EmbeddingModel.type == model_type,
                EmbeddingModel.is_active.is_(True),
                EmbeddingModel.id != except_id,
            )
            .values(is_active=False, activated_at=None)
            .execution_options(synchronize_session=False)
        )

    async def add(self, model: EmbeddingModel) -> None:
        self._session.add(model)
        await self._session.flush()

    async def delete(self, model: EmbeddingModel) -> None:
        await self._session.delete(model)
