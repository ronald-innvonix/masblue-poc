"""OpenAI-compatible asynchronous embeddings provider."""

import structlog
from openai import AsyncOpenAI, OpenAIError

from app.core.exceptions import LLMProviderError
from app.embeddings.base import EmbeddingProvider

logger = structlog.get_logger(__name__)


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Request embeddings from OpenAI-compatible APIs."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None,
        model: str,
        dimensions: int,
        send_dimensions: bool = True,
        timeout_seconds: float = 45.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        """Create a compatible client for the configured embedding model."""
        self._model = model
        self._dimensions = dimensions
        self._send_dimensions = send_dimensions
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch and verify the provider returned matching dimensions."""
        if not texts:
            return []
        try:
            if self._send_dimensions:
                response = await self._client.embeddings.create(
                    model=self._model,
                    input=texts,
                    dimensions=self._dimensions,
                )
            else:
                response = await self._client.embeddings.create(
                    model=self._model,
                    input=texts,
                )
        except (OpenAIError, TimeoutError) as exc:
            logger.error(
                "embedding_request_failed",
                provider="openai_compatible",
                model=self._model,
                error_type=type(exc).__name__,
            )
            raise LLMProviderError("Embedding provider request failed") from exc

        vectors = [
            list(item.embedding) for item in sorted(response.data, key=lambda item: item.index)
        ]
        if len(vectors) != len(texts) or any(len(vector) != self._dimensions for vector in vectors):
            raise LLMProviderError("Embedding provider returned incompatible dimensions")
        return vectors

    async def close(self) -> None:
        """Close the underlying OpenAI-compatible HTTP client."""
        await self._client.close()
