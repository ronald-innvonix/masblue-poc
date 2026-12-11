"""Unit tests for the stubbed chat API."""

from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_chat_service
from app.schemas.common import CurrentUser
from app.services.chat_service import DEFAULT_CHAT_SYSTEM_PROMPT


class _StubChatService:
    """Keep chat endpoint tests independent of configured providers and databases."""

    async def generate_reply(
        self,
        message: str,
        user: CurrentUser,
        conversation_id: Any = None,
        **kwargs: Any,
    ) -> tuple[None, str, None, None]:
        _ = message, user, conversation_id, kwargs
        return None, "This is a stubbed AI response.", None, None

    async def stream_reply(
        self,
        message: str,
        user: CurrentUser,
        conversation_id: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, str]]:
        _ = message, user, conversation_id, kwargs
        yield {"generated_title": "Hello", "conversation_id": "test-conversation"}
        yield {"token": "This "}
        yield {"token": "is "}


@pytest.fixture
def stub_chat_service(client: TestClient) -> Iterator[None]:
    """Replace the real chat dependency so tests never call external services."""
    client.app.dependency_overrides[get_chat_service] = lambda: _StubChatService()
    yield
    client.app.dependency_overrides.pop(get_chat_service, None)


def test_chat_returns_stubbed_response(
    client: TestClient,
    auth_headers: dict[str, str],
    stub_chat_service: None,
) -> None:
    """Verify authenticated chat calls return the expected placeholder shape."""
    _ = stub_chat_service
    response = client.post(
        "/api/v1/chat",
        headers=auth_headers,
        json={"message": "Hello"},
    )

    assert response.status_code == 200
    assert response.json()["conversation_id"] is None
    assert response.json()["message"] == "This is a stubbed AI response."
    assert response.json()["content_format"] == "markdown"


def test_chat_requires_bearer_token(client: TestClient) -> None:
    """Verify the chat route does not accept unauthenticated requests."""
    response = client.post("/api/v1/chat", json={"message": "Hello"})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_chat_stream_returns_server_sent_events(
    client: TestClient,
    auth_headers: dict[str, str],
    stub_chat_service: None,
) -> None:
    """Verify the stub stream uses SSE token frames and a completion marker."""
    _ = stub_chat_service
    response = client.post(
        "/api/v1/chat/stream",
        headers=auth_headers,
        json={"message": "Hello"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"content_format": "markdown"' in response.text
    assert 'data: {"token": "This "}' in response.text
    assert "data: [DONE]" in response.text


def test_default_prompt_requests_readable_markdown() -> None:
    """Verify the assistant prompt asks for nested, readable Markdown formatting."""
    assert "Use Markdown when it improves readability" in DEFAULT_CHAT_SYSTEM_PROMPT
    assert "Nest related sub-points under their parent item" in DEFAULT_CHAT_SYSTEM_PROMPT
