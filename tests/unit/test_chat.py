"""Unit tests for the stubbed chat API."""

from collections.abc import AsyncIterator, Iterator
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_chat_service
from app.llm.base import TokenUsage
from app.models.message import Message
from app.schemas.common import CurrentUser
from app.services.chat_service import DEFAULT_CHAT_SYSTEM_PROMPT, ChatService
from app.services.rag_service import RagContext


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


def test_help_prompt_history_excludes_personal_policy_turns() -> None:
    """Verify policy messages cannot cross into a later help prompt."""
    policy_id = str(uuid4())
    revision_id = str(uuid4())
    history = [
        Message(role="user", content="What is my deductible?"),
        Message(
            role="assistant",
            content="Your deductible is listed in [C1].",
            intent="personal",
            citations=[{"policy_id": policy_id, "revision_id": revision_id}],
        ),
        Message(role="user", content="Where is the claims page?"),
        Message(
            role="assistant",
            content="Open Claims from the dashboard. [C1]",
            intent="help",
            citations=[{"source_type": "manual_document", "source_id": str(uuid4())}],
        ),
        Message(role="user", content="How do I upload a file?"),
    ]
    context = RagContext(
        intent="help",
        prompt_context="[C1] Open the claims page from the dashboard.",
        citations=[{"citation_id": "C1", "source_type": "manual_document"}],
    )

    selected = ChatService._scope_history(history, context, "How do I upload a file?")

    assert [item.content for item in selected] == [
        "Where is the claims page?",
        "Open Claims from the dashboard. [C1]",
        "How do I upload a file?",
    ]


def test_policy_prompt_history_excludes_a_different_policy_scope() -> None:
    """Do not carry a prior insured's answer into the currently selected policy prompt."""
    sarah_policy_id = str(uuid4())
    revision_id = str(uuid4())
    will_policy_id = str(uuid4())
    history = [
        Message(role="user", content="What is Sarah's total property premium?"),
        Message(
            role="assistant",
            content="Sarah's total property premium is $7,970.00.",
            intent="personal",
            citations=[
                {"policy_id": sarah_policy_id, "revision_id": revision_id},
            ],
        ),
        Message(role="user", content="What is Will's policy status?"),
    ]
    context = RagContext(
        intent="personal",
        prompt_context="[C1] Will Smith policy details.",
        citations=[
            {"citation_id": "C1", "policy_id": will_policy_id, "revision_id": revision_id},
        ],
    )

    selected = ChatService._scope_history(history, context, "What is Will's policy status?")

    assert [item.content for item in selected] == ["What is Will's policy status?"]


def test_answer_without_inline_citation_keeps_citation_metadata_separate() -> None:
    """Return the grounded answer without spending response text on citation markers."""
    context = RagContext(
        intent="help",
        prompt_context="[C1] Upload the document from the Documents page.",
        citations=[{"citation_id": "C1", "source_type": "manual_document"}],
    )

    answer = ChatService._format_grounded_answer("Upload it from the dashboard.", context)

    assert answer == "Upload it from the dashboard."
    assert context.citations == [{"citation_id": "C1", "source_type": "manual_document"}]


def test_answer_strips_markers_and_source_footer() -> None:
    """Keep citation details in response metadata rather than answer text."""
    context = RagContext(
        intent="help",
        prompt_context="[C1] Upload the document from the Documents page.",
        citations=[{"citation_id": "C1", "source_type": "manual_document"}],
    )

    answer = ChatService._format_grounded_answer(
        "Open Documents and upload the file. [C1]\n\nSources: [C1] Manual, page 2",
        context,
    )

    assert answer == "Open Documents and upload the file."


def test_answer_with_unknown_citation_abstains() -> None:
    """Reject model-provided citation identifiers absent from retrieved evidence."""
    context = RagContext(
        intent="help",
        prompt_context="[C1] Upload the document from the Documents page.",
        citations=[{"citation_id": "C1", "source_type": "manual_document"}],
    )

    answer = ChatService._format_grounded_answer("Upload it [C999].", context)

    assert answer == (
        "I could not verify an answer in the available documents. Please contact support."
    )


def test_conversation_reply_is_not_forced_to_include_citations() -> None:
    """Let greetings and assistant-scope replies remain natural without RAG citations."""
    context = RagContext(
        intent="help",
        prompt_context="",
        citations=[],
        conversational=True,
    )

    assert ChatService._format_grounded_answer("Hello! What can I help with?", context) == (
        "Hello! What can I help with?"
    )


def test_usage_from_title_and_answer_calls_is_combined() -> None:
    """Persist aggregate input and output usage for all model calls in a turn."""
    combined = ChatService._combine_usage(
        TokenUsage(input_tokens=15, output_tokens=3),
        TokenUsage(input_tokens=40, output_tokens=9),
    )

    assert combined == TokenUsage(input_tokens=55, output_tokens=12)
