"""Resolve the active embedding model and generate its document vectors."""

from uuid import UUID

from openai import AsyncOpenAI

from app.core.exceptions import ServiceConfigurationError
from app.embeddings.openai_provider import OpenAICompatibleEmbeddingProvider
from app.llm.openai_provider import GEMINI_OPENAI_BASE_URL
from app.models.embedding_model import EmbeddingModel


class EmbeddingService:
    """Pair one active registry model with an asynchronous embedding client."""

    def __init__(self, model: EmbeddingModel) -> None:
        """Build a provider from one validated active model registry row."""
        if not model.provider or not model.model_name or not model.dimensions:
            raise ServiceConfigurationError
        provider_name = model.provider.lower()
        if provider_name not in {
            "openai",
            "openai_compatible",
            "gemini",
        }:
            raise ServiceConfigurationError
        base_url = model.base_url
        if provider_name == "gemini" and not base_url:
            base_url = GEMINI_OPENAI_BASE_URL
        if provider_name == "openai_compatible" and not base_url:
            raise ServiceConfigurationError
        api_key = model.api_key or ("local-dev-key" if model.base_url else None)
        if not api_key:
            raise ServiceConfigurationError
        if model.dimensions > 16_000:
            raise ServiceConfigurationError
        self.model_id: UUID = model.id
        self.model_name = model.model_name
        self.provider = model.provider
        self.dimensions = model.dimensions
        self.distance_metric = model.distance_metric or "cosine"
        self._gemini_embedding_2 = (
            provider_name == "gemini" and model.model_name == "gemini-embedding-2"
        )
        self._provider = OpenAICompatibleEmbeddingProvider(
            api_key=api_key,
            base_url=base_url,
            model=model.model_name,
            dimensions=model.dimensions,
            send_dimensions=not (self._gemini_embedding_2 and model.dimensions == 3072),
            client=AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=45.0,
            ),
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for text chunks through the active model."""
        return await self._provider.embed(texts)

    async def embed_documents(
        self,
        texts: list[str],
        *,
        title: str | None = None,
    ) -> list[list[float]]:
        """Embed document chunks with the retrieval-document format when needed."""
        if self._gemini_embedding_2:
            document_title = title or "none"
            texts = [f"title: {document_title} | text: {value}" for value in texts]
        return await self._provider.embed(texts)

    async def embed_query(self, query: str) -> list[float]:
        """Embed one retrieval query using the model's recommended query format."""
        if self._gemini_embedding_2:
            query = f"task: search result | query: {query}"
        return (await self._provider.embed([query]))[0]

    async def close(self) -> None:
        """Close the per-use embedding client."""
        await self._provider.close()
