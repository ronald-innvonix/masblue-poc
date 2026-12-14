"""Abstract asynchronous LLM provider contract and shared message/config types."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from app.core.exceptions import LLMProviderError

MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Provider-agnostic chat turn passed to an LLM backend."""

    role: MessageRole
    content: str


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Execution parameters controlling model selection and sampling."""

    model: str
    temperature: float = 0.0
    max_tokens: int | None = None
    timeout_seconds: float = 30.0


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Provider-reported token counts for one model request."""

    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Generated text and provider-reported usage metadata."""

    text: str
    usage: TokenUsage = TokenUsage()


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """A streamed text delta or terminal usage update."""

    text: str = ""
    usage: TokenUsage | None = None


class LLMProvider(ABC):
    """Define the provider contract consumed by chat and intent services."""

    @abstractmethod
    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        """Generate a complete response for the given conversation messages."""

    async def describe_image(self, image: bytes, prompt: str, config: ModelConfig) -> str:
        """Describe an image when the configured provider supports vision input."""
        _ = image, prompt, config
        raise LLMProviderError("Configured provider does not support image input")

    async def generate_with_usage(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> GenerationResult:
        """Generate text and return usage when supported by the provider."""
        return GenerationResult(await self.generate(messages, config))

    async def stream_with_usage(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[StreamEvent]:
        """Stream text and emit a terminal usage event when supported."""
        async for text in self.stream(messages, config):
            yield StreamEvent(text=text)
        yield StreamEvent(usage=TokenUsage())

    @abstractmethod
    def stream(self, messages: list[ChatMessage], config: ModelConfig) -> AsyncIterator[str]:
        """Return an asynchronous stream of response text chunks."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying HTTP/SDK client resources when applicable."""
