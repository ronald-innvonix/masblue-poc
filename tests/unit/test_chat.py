"""Unit tests for the stubbed chat API."""

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.deps import get_chat_service
from app.llm.base import GenerationResult, ModelConfig, TokenUsage
from app.models.conversation import Conversation
from app.models.message import Message
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.common import CurrentUser
from app.services.chat_service import (
    DEFAULT_CHAT_SYSTEM_PROMPT,
    INPUT_LIMIT_REPLY,
    MARKDOWN_RESPONSE_GUIDANCE,
    RESPONSE_LIMIT_REPLY,
    ChatService,
)
from app.services.rag_service import (
    _PRODUCT_CATALOG_QUERY,
    _RECENT_CLAIMS_QUERY,
    _RECENT_POLICY_ACTIVITY_QUERY,
    RagContext,
)
from app.utils.document_text import count_tokens


class _PromptSuggestionProvider:
    """Return a configured selection and retain the prompt for guardrail assertions."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[Any] = []

    async def generate_with_usage(self, messages: list[Any], config: Any) -> GenerationResult:
        _ = config
        self.messages = messages
        return GenerationResult(self.response)


class _PromptSuggestionHistory:
    """Keep suggestion history behavior observable without a database session."""

    def __init__(self, recent_ids: list[str] | None = None) -> None:
        self.recent_ids = recent_ids or []
        self.recorded: list[str] = []

    async def get_recent_ids(self, user_id: Any) -> list[str]:
        _ = user_id
        return self.recent_ids

    async def record(self, user_id: Any, suggestion_ids: list[str]) -> None:
        _ = user_id
        self.recorded = suggestion_ids


@pytest.mark.parametrize("user_type", ["1", "2", "3", "4"])
def test_every_suggestion_candidate_has_a_supported_role_scoped_route(
    user_type: str,
) -> None:
    """Keep every selectable prompt answerable through a known grounded data path."""
    candidates = ChatService._suggestion_candidates(user_type, {})
    groups = ChatService._suggestion_required_groups(user_type)

    assert len(candidates) == len(set(candidates.values()))
    assert set(candidates) == set().union(*groups)
    for group_index, group in enumerate(groups):
        for candidate_id in group:
            prompt = candidates[candidate_id]
            if user_type == "4" and group_index == 0:
                assert "polic" in prompt.casefold()
                assert not _PRODUCT_CATALOG_QUERY.search(prompt)
            elif user_type == "4":
                assert _PRODUCT_CATALOG_QUERY.search(prompt), prompt
            elif group_index == 0:
                assert _RECENT_POLICY_ACTIVITY_QUERY.search(prompt), prompt
            elif group_index == 1:
                assert _RECENT_CLAIMS_QUERY.search(prompt), prompt
            else:
                assert _RECENT_POLICY_ACTIVITY_QUERY.search(prompt) or _RECENT_CLAIMS_QUERY.search(
                    prompt
                ), prompt


@pytest.mark.asyncio
async def test_response_endings_use_the_current_role_and_authorized_evidence() -> None:
    """Ground both separate response endings in the answer's scoped evidence."""
    provider = _PromptSuggestionProvider(
        '{"insight":"Among the listed policies, P-01 has the highest premium.",'
        '"follow_up":"Would you like me to review its coverage details?"}'
    )


    service = object.__new__(ChatService)
    service._provider = provider
    service._model_config = ModelConfig(model="stub")
    service._max_input_tokens = 12_000
    context = RagContext(
        intent="personal",
        prompt_context="[C1] P-01 total premium is 5000. [C1] P-02 total premium is 3000.",
        citations=[{"citation_id": "C1", "source_type": "policy_database"}],
    )

    insight, follow_up, usage = await service._generate_response_suggestions(
        message="List my 2026 policies",
        answer="I found two policies from 2026.",
        user_type="1",
        history=[Message(role="user", content="List my 2026 policies")],
        context=context,
    )
    combined = service._append_response_insight("I found two policies from 2026.", insight)

    assert insight == "Among the listed policies, P-01 has the highest premium."
    assert follow_up == "Would you like me to review its coverage details?"
    assert combined.endswith(
        "**Useful insight:** Among the listed policies, P-01 has the highest premium."
    )
    assert "Next question" not in combined
    assert usage is not None
    payload = json.loads(provider.messages[1].content)
    assert payload["verified_role"] == "1"
    assert "P-01 total premium is 5000" in payload["authorized_evidence"]


def test_fallback_intent_routes_indirect_purchase_questions_to_policy_data() -> None:
    """Recognize purchase meaning even when the user omits the word policy."""
    conversation = Conversation(user_id="user-1", policy_context={})

    assert ChatService._fallback_intent("What have I purchased?", conversation, []) == "personal"


def test_inline_next_question_becomes_a_guarded_structured_suggestion() -> None:
    answer = (
        "There are two suspended policies in the recent records.\n\n"
        "**Next question:** Would you like to see the details for the suspended policies?"
    )
    clean_answer, extracted = ChatService._remove_inline_follow_up(answer)
    context = RagContext(
        intent="personal",
        prompt_context="Two suspended policies were found.",
        citations=[{"citation_id": "C1", "source_type": "policy_database"}],
    )

    assert clean_answer == "There are two suspended policies in the recent records."
    assert extracted == "Would you like to see the details for the suspended policies?"
    assert ChatService._sanitize_extracted_follow_up(
        extracted,
        clean_answer,
        context,
        "1",
    ) == extracted
    assert ChatService._sanitize_extracted_follow_up(
        extracted,
        "I couldn't find a matching policy.",
        context,
        "1",
    ) is None


@pytest.mark.asyncio
async def test_client_product_suggestion_requires_policy_and_catalog_evidence() -> None:
    """Do not suggest a product fit when only catalog or policy evidence is present."""
    provider = _PromptSuggestionProvider(
        '{"insight":"An optional add-on could complement your current coverage.",'
        '"follow_up":"Would you like me to compare the available options?"}'
    )
    service = object.__new__(ChatService)
    service._provider = provider
    service._model_config = ModelConfig(model="stub")
    service._max_input_tokens = 12_000
    context = RagContext(
        intent="product",
        prompt_context="[C1] Flood coverage can be added to eligible property policies.",
        citations=[{"citation_id": "C1", "source_type": "policy_type_database"}],
    )

    insight, follow_up, _ = await service._generate_response_suggestions(
        message="What add-ons could I consider?",
        answer="Flood coverage is available for eligible property policies.",
        user_type="4",
        history=[],
        context=context,
    )

    assert insight is None
    assert follow_up == "Would you like me to compare the available options?"

    context.citations.append(
        {
            "citation_id": "C2",
            "source_type": "policy_database",
            "fields": ["policy_insights"],
        }
    )
    supported_insight, _, _ = await service._generate_response_suggestions(
        message="What add-ons could I consider?",
        answer="Flood coverage is available for eligible property policies.",
        user_type="4",
        history=[],
        context=context,
    )
    assert supported_insight == "An optional add-on could complement your current coverage."

    provider.response = (
        '{"insight":"You should buy the add-on now.",'
        '"follow_up":"Would you like me to compare the available options?"}'
    )
    purchase_directive, _, _ = await service._generate_response_suggestions(
        message="What add-ons could I consider?",
        answer="Flood coverage is available for eligible property policies.",
        user_type="4",
        history=[],
        context=context,
    )
    assert purchase_directive is None


@pytest.mark.asyncio
async def test_response_suggestions_skip_no_result_answers() -> None:
    """Avoid adding engagement text to a response with no matching data."""
    provider = _PromptSuggestionProvider(
        '{"insight":"Review a related policy.","follow_up":"Would you like that?"}'
    )
    service = object.__new__(ChatService)
    service._provider = provider
    service._model_config = ModelConfig(model="stub")
    service._max_input_tokens = 12_000
    context = RagContext(
        intent="personal",
        prompt_context="",
        citations=[{"citation_id": "DB1", "source_type": "policy_database"}],
        fallback="I found no claims in the policies available to your account.",
    )

    result = await service._generate_response_suggestions(
        message="Show recent claims",
        answer=context.fallback or "",
        user_type="1",
        history=[],
        context=context,
    )

    assert result == (None, None, None)
    assert provider.messages == []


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


@pytest.mark.asyncio
async def test_suggestions_llm_selects_only_super_admin_monitoring_prompts() -> None:
    """Keep LLM-selected super-admin prompts within policy and claim monitoring topics."""
    provider = _PromptSuggestionProvider(
        '{"suggestion_ids":["admin_recent_claim_status","admin_policy_user_review",'
        '"admin_policy_follow_up"]}'
    )
    history = _PromptSuggestionHistory()
    service = object.__new__(ChatService)
    service._provider = provider
    service._model_config = ModelConfig(model="stub")
    service._rag = None
    service._prompt_suggestion_history = history

    suggestions = await service.generate_suggested_prompts(
        uuid4(),
        "1",
        {"has_accessible_policies": True, "nearest_active_policy_expiry_window": "none"},
    )

    assert suggestions == [
        "Check the status of recent claims",
        "Review the latest policy records across accounts",
        "Show the latest policy records across accounts",
    ]
    assert (
        "Every candidate has a supported, role-scoped answer path" in provider.messages[0].content
    )
    assert "Never write, paraphrase, or modify prompt text" in provider.messages[0].content
    request = json.loads(provider.messages[1].content)
    assert request["required_topic_groups"][0] == [
        "admin_agency_policy_review",
        "admin_policy_change_review",
        "admin_policy_renewal_review",
        "admin_policy_user_review",
        "admin_policyholder_review",
    ]
    assert {item["id"] for item in request["candidates"]} == {
        "admin_policy_user_review",
        "admin_policyholder_review",
        "admin_agency_policy_review",
        "admin_policy_change_review",
        "admin_policy_renewal_review",
        "admin_recent_claim_status",
        "admin_recent_claim_activity",
        "admin_open_claims",
        "admin_claims_needing_review",
        "admin_claim_status_changes",
        "admin_policy_follow_up",
        "admin_claim_follow_up",
        "admin_agency_monitoring",
        "admin_recent_policy_activity",
        "admin_claim_volume",
    }


@pytest.mark.asyncio
async def test_client_suggestion_selection_requires_policy_and_coverage_topics() -> None:
    """Reject a client LLM selection that omits the allowed coverage comparison topic."""
    provider = _PromptSuggestionProvider(
        '{"suggestion_ids":["client_policy_review","client_new_policy_type",'
        '"client_policy_status"]}'
    )
    service = object.__new__(ChatService)
    service._provider = provider
    service._model_config = ModelConfig(model="stub")
    service._rag = None
    service._prompt_suggestion_history = _PromptSuggestionHistory()

    suggestions = await service.generate_suggested_prompts(
        uuid4(),
        "4",
        {
            "has_accessible_policies": True,
            "nearest_active_policy_expiry_window": "within_30_days",
        },
    )

    assert suggestions == [
        "List my current policies",
        "Could a new policy type complement my current coverage?",
        "Compare available policy types and coverage options",
    ]


@pytest.mark.asyncio
async def test_suggestions_exclude_recent_ids_and_rotate_to_fresh_variants() -> None:
    """Use alternate approved phrasings before reusing recently shown suggestions."""
    provider = _PromptSuggestionProvider(
        '{"suggestion_ids":["admin_policyholder_review",'
        '"admin_recent_claim_activity","admin_agency_monitoring"]}'
    )
    history = _PromptSuggestionHistory(
        recent_ids=[
            "admin_policy_user_review",
            "admin_recent_claim_status",
            "admin_policy_follow_up",
        ]
    )
    service = object.__new__(ChatService)
    service._provider = provider
    service._model_config = ModelConfig(model="stub")
    service._rag = None
    service._prompt_suggestion_history = history

    suggestions = await service.generate_suggested_prompts(
        uuid4(),
        "1",
        {"has_accessible_policies": True, "nearest_active_policy_expiry_window": "none"},
    )

    request = json.loads(provider.messages[1].content)
    candidate_ids = {item["id"] for item in request["candidates"]}
    assert "admin_policy_user_review" not in candidate_ids
    assert "admin_recent_claim_status" not in candidate_ids
    assert "admin_policy_follow_up" not in candidate_ids
    assert suggestions == [
        "Show the most recent policy records across accounts",
        "Show recent claim activity",
        "Summarize the latest policy records across accounts",
    ]
    assert history.recorded == [
        "admin_policyholder_review",
        "admin_recent_claim_activity",
        "admin_agency_monitoring",
    ]


@pytest.mark.asyncio
async def test_suggestions_reuse_only_stalest_option_for_depleted_topic() -> None:
    """Keep other topics fresh when one topic has exhausted its variants."""
    provider = _PromptSuggestionProvider(
        '{"suggestion_ids":["admin_policy_user_review",'
        '"admin_recent_claim_activity","admin_agency_monitoring"]}'
    )
    history = _PromptSuggestionHistory(
        recent_ids=[
            "admin_policy_user_review",
            "admin_recent_claim_status",
            "admin_policy_follow_up",
            "admin_policyholder_review",
            "admin_agency_policy_review",
            "admin_policy_change_review",
            "admin_policy_renewal_review",
        ]
    )
    service = object.__new__(ChatService)
    service._provider = provider
    service._model_config = ModelConfig(model="stub")
    service._rag = None
    service._prompt_suggestion_history = history

    await service.generate_suggested_prompts(
        uuid4(),
        "1",
        {"has_accessible_policies": True, "nearest_active_policy_expiry_window": "none"},
    )

    candidate_ids = {
        item["id"] for item in json.loads(provider.messages[1].content)["candidates"]
    }
    assert "admin_policy_user_review" in candidate_ids
    assert "admin_policyholder_review" not in candidate_ids
    assert "admin_agency_policy_review" not in candidate_ids
    assert "admin_policy_change_review" not in candidate_ids
    assert "admin_policy_renewal_review" not in candidate_ids
    assert "admin_recent_claim_activity" in candidate_ids
    assert "admin_agency_monitoring" in candidate_ids


@pytest.mark.parametrize("removed_field", ["intent", "policy_id"])
def test_chat_request_rejects_caller_supplied_routing_fields(removed_field: str) -> None:
    """Require intent and policy selection to come from classification and chat memory."""
    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"message": "What is the premium?", removed_field: "personal"})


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


def test_prompt_applies_markdown_guidance_to_custom_and_default_prompts() -> None:
    """Keep a Markdown response contract even when the system prompt is customized."""
    assert "Format every response as Markdown" in MARKDOWN_RESPONSE_GUIDANCE
    assert "Nest related sub-points under their parent item" in MARKDOWN_RESPONSE_GUIDANCE

    for base_prompt in (DEFAULT_CHAT_SYSTEM_PROMPT, "Custom assistant instructions", None):
        service = object.__new__(ChatService)
        service._system_prompt = base_prompt
        messages = service._build_messages([], RagContext("other", "", []))

        assert MARKDOWN_RESPONSE_GUIDANCE in messages[0].content


def test_chat_response_declares_markdown_content_format() -> None:
    """Expose Markdown rendering metadata to chat clients."""
    response = ChatResponse(conversation_id=None, message="Hello")

    assert response.content_format == "markdown"


def test_token_limits_reject_long_input_and_clamp_generated_output() -> None:
    """Check incoming and assembled prompt budgets and bound provider output tokens."""
    service = object.__new__(ChatService)
    service._max_input_tokens = 2
    service._max_output_tokens = 128
    service._model_config = ModelConfig(model="test-model", max_tokens=512)

    assert service._input_exceeds_limit("a very long question")
    assert not service._response_exceeds_limit(RESPONSE_LIMIT_REPLY)
    assert service._bounded_response_config().max_tokens == 128
    assert "shorter, more specific query" in INPUT_LIMIT_REPLY
    assert count_tokens(RESPONSE_LIMIT_REPLY) < 64
    service._max_output_tokens = 1
    assert service._response_exceeds_limit("A response that is much too long")


def test_response_token_limit_respects_a_smaller_model_configured_cap() -> None:
    """Keep a provider's lower configured generation cap when it is below the chat cap."""
    service = object.__new__(ChatService)
    service._max_output_tokens = 2_048
    service._model_config = ModelConfig(model="test-model", max_tokens=512)

    assert service._bounded_response_config().max_tokens == 512


def test_fallback_classifier_does_not_reuse_help_intent_for_a_joke() -> None:
    """Treat an unrelated joke request as other even after a help answer."""
    conversation = type("ConversationStub", (), {"policy_context": {}})()
    history = [Message(role="assistant", content="Help answer", intent="help")]

    assert ChatService._fallback_intent("Tell me a joke", conversation, history) == "other"
    funny_one_intent = ChatService._fallback_intent(
        "Could you tell me a funny one?",
        conversation,
        history,
    )
    assert funny_one_intent == "other"
    assert ChatService._fallback_intent("Make me laugh", conversation, history) == "other"
    assert ChatService._fallback_intent("Can you make that shorter?", conversation, history) == (
        "help"
    )
    assert (
        ChatService._fallback_intent(
            "Tell me about third party integrations",
            conversation,
            history,
        )
        == "help"
    )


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


def test_answer_replaces_internal_uuids_with_custom_module_references() -> None:
    """Do not expose INVX UUIDs when a matching policy or quote code is available."""
    policy_uuid = str(uuid4())
    quote_uuid = str(uuid4())
    context = RagContext(
        intent="personal",
        prompt_context="The saved quote has a status.",
        citations=[
            {
                "citation_id": "C1",
                "source_type": "policy_database",
                "source_id": policy_uuid,
                "policy_id": policy_uuid,
                "policy_code": "P-11-2026-4",
                "quote_id": quote_uuid,
                "quote_code": "Q-11-2026-15",
                "revision_id": str(uuid4()),
                "revision_label": "R1",
            }
        ],
    )

    answer = ChatService._format_grounded_answer(
        f"Policy {policy_uuid} uses quote {quote_uuid}.",
        context,
    )

    assert answer == "Policy P-11-2026-4 uses quote Q-11-2026-15."
    assert policy_uuid not in answer
    assert quote_uuid not in answer


def test_unmapped_uuid_is_removed_from_answer_and_public_citations() -> None:
    """Hide internal UUIDs when no customer-facing INVX reference is available."""
    internal_uuid = str(uuid4())
    answer = ChatService._format_grounded_answer(
        f"The record is {internal_uuid}.",
        RagContext(intent="help", prompt_context="", citations=[], conversational=True),
    )
    citations = ChatService.sanitize_public_citations(
        [
            {
                "citation_id": "C1",
                "source_id": internal_uuid,
                "policy_id": internal_uuid,
                "policy_code": "P-11-2026-4",
                "revision_id": str(uuid4()),
            }
        ]
    )

    assert answer == "The record is the referenced record."
    assert citations == [{"citation_id": "C1", "policy_code": "P-11-2026-4"}]
    assert internal_uuid not in str(citations)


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


async def test_classifier_receives_recent_user_context_and_saves_usage() -> None:
    """Use prior user turns to classify a policy follow-up and retain classifier tokens."""
    from app.llm.base import GenerationResult

    class _Classifier:
        async def generate_with_usage(self, messages: Any, config: Any) -> GenerationResult:
            _ = config
            prompt = "\n".join(item.content for item in messages).lower()
            assert "what about that?" in prompt
            assert "what is my policy premium?" in prompt
            assert "your premium is $100" in prompt
            assert "prior assistant intent: personal" in prompt
            assert "an authorized policy is selected: true" in prompt
            return GenerationResult("personal", TokenUsage(input_tokens=21, output_tokens=1))

    service = object.__new__(ChatService)
    service._intent_provider = _Classifier()
    service._intent_config = object()
    service._max_input_tokens = 12_000
    conversation = type(
        "ConversationStub",
        (),
        {"policy_context": {"policy_id": str(uuid4()), "revision_id": str(uuid4())}},
    )()
    history = [
        Message(role="user", content="What is my policy premium?"),
        Message(role="assistant", content="Your premium is $100.", intent="personal"),
        Message(role="user", content="What about that?"),
    ]

    intent, usage = await service._classify_intent("What about that?", history, conversation)

    assert intent == "personal"
    assert usage == TokenUsage(input_tokens=21, output_tokens=1)


async def test_classifier_does_not_send_prompt_over_configured_input_limit() -> None:
    """Stop before the classifier provider when its complete prompt exceeds the cap."""
    service = object.__new__(ChatService)
    service._max_input_tokens = 1
    conversation = type("ConversationStub", (), {"policy_context": {}})()

    intent, usage = await service._classify_intent("Help", [], conversation)

    assert intent == "__input_limit__"
    assert usage is None
