"""OpenAI-compatible LLM provider covering OpenAI, Grok (xAI), Gemini, and local servers."""

from base64 import b64encode
from collections.abc import AsyncIterator
from typing import Any

import structlog
from openai import AsyncOpenAI, OpenAIError

from app.core.exceptions import LLMProviderError
from app.llm.base import (
    ChatMessage,
    GenerationResult,
    LLMProvider,
    ModelConfig,
    StreamEvent,
    TokenUsage,
)

logger = structlog.get_logger(__name__)

GROK_DEFAULT_BASE_URL = "https://api.x.ai/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _is_gpt5_reasoning_model(model: str) -> bool:
    """Return whether model defaults to GPT-5 reasoning behavior."""
    return model.lower().split("/")[-1].startswith("gpt-5")


def _provider_error_fields(exc: Exception) -> dict[str, Any]:
    """Return safe provider error metadata without logging request or response text."""
    fields: dict[str, Any] = {"error_type": type(exc).__name__}
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        fields["http_status"] = status_code

    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else None
    if isinstance(error, dict):
        for key in ("code", "param"):
            value = error.get(key)
            if isinstance(value, str | int):
                fields[f"provider_{key}"] = value
    return fields


class OpenAICompatibleProvider(LLMProvider):
    """Async chat completions provider backed by the OpenAI SDK."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        """Initialize an AsyncOpenAI client or accept a prebuilt test client."""
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
        )

    @staticmethod
    def _format_messages(messages: list[ChatMessage]) -> list[dict[str, str]]:
        """Serialize provider-agnostic messages into OpenAI chat dicts."""
        return [{"role": message.role, "content": message.content} for message in messages]

    @staticmethod
    def _build_kwargs(
        messages: list[ChatMessage],
        config: ModelConfig,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """Build completion arguments while omitting unset optional limits."""
        kwargs: dict[str, Any] = {
            "model": config.model,
            "messages": OpenAICompatibleProvider._format_messages(messages),
            "stream": stream,
            "timeout": config.timeout_seconds,
        }
        # GPT-5 reasoning models default to medium effort. OpenAI rejects
        # sampling parameters such as temperature unless reasoning_effort is
        # explicitly set to none, so let the model use its default behavior.
        if not _is_gpt5_reasoning_model(config.model):
            kwargs["temperature"] = config.temperature
        if config.max_tokens is not None:
            token_limit_param = (
                "max_completion_tokens"
                if _is_gpt5_reasoning_model(config.model)
                else "max_tokens"
            )
            kwargs[token_limit_param] = config.max_tokens
        if stream:
            kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    @staticmethod
    def _token_usage(value: Any) -> TokenUsage:
        usage = getattr(value, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", None)
        output_tokens = getattr(usage, "completion_tokens", None)
        return TokenUsage(
            input_tokens=input_tokens if isinstance(input_tokens, int) else None,
            output_tokens=output_tokens if isinstance(output_tokens, int) else None,
        )

    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        """Generate a complete response via the OpenAI chat completions endpoint."""
        return (await self.generate_with_usage(messages, config)).text

    async def generate_with_usage(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> GenerationResult:
        """Generate a complete response and capture provider-reported token usage."""
        try:
            response = await self._client.chat.completions.create(
                **self._build_kwargs(messages, config, stream=False),
            )
        except (OpenAIError, TimeoutError) as exc:
            logger.error(
                "llm_generate_failed",
                provider=self.provider_name,
                model=config.model,
                **_provider_error_fields(exc),
            )
            raise LLMProviderError() from exc

        choices = getattr(response, "choices", None) or []
        if not choices:
            logger.error(
                "llm_empty_choices",
                provider=self.provider_name,
                model=config.model,
            )
            raise LLMProviderError("Upstream LLM returned an empty response")
        content: str | None = choices[0].message.content
        if content is None:
            content = ""
        return GenerationResult(text=content, usage=self._token_usage(response))

    async def describe_image(self, image: bytes, prompt: str, config: ModelConfig) -> str:
        """Ask an OpenAI-compatible vision model to describe a PDF image."""
        encoded = b64encode(image).decode("ascii")
        kwargs: dict[str, Any] = {
            "model": config.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{encoded}"},
                        },
                    ],
                }
            ],
            "timeout": config.timeout_seconds,
        }
        if not _is_gpt5_reasoning_model(config.model):
            kwargs["temperature"] = 0
        if config.max_tokens is not None:
            token_limit_param = (
                "max_completion_tokens"
                if _is_gpt5_reasoning_model(config.model)
                else "max_tokens"
            )
            kwargs[token_limit_param] = config.max_tokens
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except (OpenAIError, TimeoutError) as exc:
            logger.error(
                "llm_image_analysis_failed",
                provider=self.provider_name,
                model=config.model,
                **_provider_error_fields(exc),
            )
            raise LLMProviderError("Image analysis provider request failed") from exc
        choices = getattr(response, "choices", None) or []
        if not choices or not choices[0].message.content:
            raise LLMProviderError("Image analysis provider returned an empty response")
        return str(choices[0].message.content)

    async def _stream_tokens(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[str]:
        """Yield non-empty delta text chunks from a streaming completion response."""
        async for event in self._stream_events(messages, config):
            if event.text:
                yield event.text

    async def _stream_events(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[StreamEvent]:
        """Yield text deltas and the provider's terminal usage data."""
        try:
            stream = await self._client.chat.completions.create(
                **self._build_kwargs(messages, config, stream=True),
            )
            usage = TokenUsage()
            async for chunk in stream:
                usage = self._token_usage(chunk)
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                token: str | None = getattr(delta, "content", None)
                if token:
                    yield StreamEvent(text=token)
            yield StreamEvent(usage=usage)
        except (OpenAIError, TimeoutError) as exc:
            logger.error(
                "llm_stream_failed",
                provider=self.provider_name,
                model=config.model,
                **_provider_error_fields(exc),
            )
            raise LLMProviderError() from exc

    def stream(self, messages: list[ChatMessage], config: ModelConfig) -> AsyncIterator[str]:
        """Return an async iterator of text deltas from the completion stream."""
        return self._stream_tokens(messages, config)

    def stream_with_usage(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[StreamEvent]:
        """Return streamed text and terminal usage metadata."""
        return self._stream_events(messages, config)

    async def close(self) -> None:
        """Close the underlying AsyncOpenAI HTTP client."""
        await self._client.close()


class OpenAIProvider(OpenAICompatibleProvider):
    """Official OpenAI provider."""

    provider_name = "openai"


class GrokProvider(OpenAICompatibleProvider):
    """xAI Grok provider using xAI's OpenAI-compatible endpoint."""

    provider_name = "grok"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        """Default base_url to xAI's API unless explicitly overridden."""
        super().__init__(
            api_key=api_key,
            base_url=base_url or GROK_DEFAULT_BASE_URL,
            timeout_seconds=timeout_seconds,
            client=client,
        )


class GeminiProvider(OpenAICompatibleProvider):
    """Google Gemini provider via Gemini's OpenAI-compatible API."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        """Default base_url to Gemini's OpenAI-compatible endpoint unless overridden."""
        super().__init__(
            api_key=api_key,
            base_url=base_url or GEMINI_OPENAI_BASE_URL,
            timeout_seconds=timeout_seconds,
            client=client,
        )
