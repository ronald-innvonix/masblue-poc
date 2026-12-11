"""OpenAI-compatible asynchronous embeddings provider."""

import re

import structlog
from openai import AsyncOpenAI, OpenAIError, RateLimitError

from app.core.exceptions import LLMProviderError
from app.embeddings.base import EmbeddingProvider

logger = structlog.get_logger(__name__)

_QUOTA_DETAIL_PATTERN = re.compile(
    r"Quota exceeded for metric:\s*(?P<metric>[\w./-]+),\s*"
    r"limit:\s*(?P<limit>\d+),\s*"
    r"model:\s*(?P<model>[\w./-]+),\s*"
    r"description:\s*(?P<description>[^\n]+)",
    re.IGNORECASE,
)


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
            provider_message = getattr(exc, "message", None)
            logger.error(
                "embedding_request_failed",
                provider="openai_compatible",
                model=self._model,
                error_type=type(exc).__name__,
                http_status=getattr(exc, "status_code", None),
                provider_message=(
                    provider_message[:500]
                    if isinstance(provider_message, str)
                    else None
                ),
                provider_request_id=getattr(exc, "request_id", None),
            )
            message = (
                _rate_limit_message(exc, self._model)
                if isinstance(exc, RateLimitError)
                else "Embedding provider request failed"
            )
            raise LLMProviderError(message) from exc

        indices = [item.index for item in response.data]
        has_complete_indices = (
            all(index is not None for index in indices)
            and sorted(index for index in indices if index is not None)
            == list(range(len(indices)))
        )
        data = (
            sorted(
                response.data,
                key=lambda item: item.index if item.index is not None else 0,
            )
            if has_complete_indices
            else response.data
        )
        vectors = [list(item.embedding) for item in data]
        if len(vectors) != len(texts) or any(len(vector) != self._dimensions for vector in vectors):
            raise LLMProviderError("Embedding provider returned incompatible dimensions")
        return vectors

    async def close(self) -> None:
        """Close the underlying OpenAI-compatible HTTP client."""
        await self._client.close()


def _rate_limit_message(exc: RateLimitError, model: str) -> str:
    """Summarize quota fields for clients without returning the raw provider payload."""
    match = _QUOTA_DETAIL_PATTERN.search(exc.message)
    if match is None:
        return (
            f"Embedding rate limit reached for {model}. Check the provider project's "
            "quota and retry after its limit window resets."
        )

    metric = match.group("metric").lower()
    description = match.group("description").lower()
    if "requests per minute" in description:
        unit = "requests per minute"
    elif "requests per day" in description:
        unit = "requests per day"
    elif "tokens per minute" in description:
        unit = "tokens per minute"
    else:
        unit = "requests"

    tier = "Free-tier " if "free_tier" in metric or "free tier" in description else ""
    provider_model = match.group("model")
    limit = match.group("limit")
    return (
        f"{tier}embedding quota exceeded: the limit of {limit} {unit} was reached "
        f"for {provider_model}. Check the provider project's quota or retry after "
        "the limit window resets."
    )
