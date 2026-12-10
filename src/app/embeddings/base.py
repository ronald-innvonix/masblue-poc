"""Define the provider-agnostic embedding contract."""

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Generate query and document vectors with one configured model."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector for every input text."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying provider resources."""
