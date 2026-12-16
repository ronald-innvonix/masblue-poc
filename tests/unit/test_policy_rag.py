"""Verify authorization filters and variable-dimension RAG utilities."""

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.core.exceptions import AppError
from app.models.conversation import Conversation
from app.repositories.chunk_repo import ChunkRepository
from app.repositories.policy_repo import PolicyMetadata, PolicyRepository, PublicUserIdentity
from app.services.manual_ingestion_service import ManualIngestionService
from app.services.rag_service import (
    _LATEST_REQUEST,
    _POLICY_CODE,
    _POLICYHOLDER_NAME,
    _REVISION_LABEL,
    RagService,
    _format_policy_metadata,
    _requested_metadata_fields,
)
from app.utils.document_text import chunks_from_pages


async def test_policy_question_uses_role_scoped_retrieval_without_endpoint_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use normal policy retrieval while leaving authorization to the policy repository."""
    service = object.__new__(RagService)

    async def prepare_policy_context(
        self: RagService,
        **kwargs: Any,
    ) -> Any:
        _ = self, kwargs
        from app.services.rag_service import RagContext

        return RagContext(
            intent="personal",
            prompt_context="[C1] The policy covers the selected loss.",
            citations=[{"citation_id": "C1", "source_type": "policy_document"}],
        )

    monkeypatch.setattr(RagService, "_prepare_policy_context", prepare_policy_context)

    context = await service.prepare_context(
        message="What does my policy cover?",
        conversation=Conversation(user_id="user-1", policy_context={}),
        user_id="user-1",
        intent_hint="help",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.intent == "personal"
    assert context.citations[0]["source_type"] == "policy_document"
    assert context.fallback is None


@pytest.mark.parametrize(
    "message",
    ["hello", "What can you help me with?", "What are you capable of?"],
)
async def test_greetings_and_capability_questions_get_a_friendly_reply(
    message: str,
) -> None:
    """Route greetings and capability questions to the model with a scoped note."""
    service = object.__new__(RagService)

    context = await service.prepare_context(
        message=message,
        conversation=Conversation(user_id="user-1", policy_context={}),
        user_id="user-1",
        intent_hint="help",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.intent == "help"
    assert context.conversational is True
    assert context.fallback is None
    assert context.scope_notice is not None
    assert "system flows" in context.scope_notice
    assert "authorized to access" in context.scope_notice


def test_unsupported_query_gets_a_kind_in_scope_redirect() -> None:
    """Offer supported topics instead of a blunt no-result error."""
    service = object.__new__(RagService)

    reply = service._out_of_scope_reply()

    assert "Could you share the screen, step, or action" in reply
    assert "policy" in reply


class _EmptyMappings:
    """Return no rows from a captured retrieval query."""

    def all(self) -> list[dict[str, Any]]:
        return []


class _EmptyResult:
    """Provide the mapping interface used by chunk retrieval."""

    def mappings(self) -> _EmptyMappings:
        return _EmptyMappings()

    def scalar_one_or_none(self) -> None:
        return None

    def one_or_none(self) -> None:
        return None

    def scalars(self) -> Any:
        return self

    def all(self) -> list[Any]:
        return []


class _FakeSession:
    """Capture SQL statements issued by a repository without PostgreSQL."""

    def __init__(self) -> None:
        self.statements: list[tuple[str, dict[str, Any]]] = []

    async def execute(
        self,
        statement: Any,
        parameters: dict[str, Any] | None = None,
    ) -> _EmptyResult:
        self.statements.append((str(statement), parameters or {}))
        return _EmptyResult()


class _TermsRestrictedSession(_FakeSession):
    """Simulate a read-only DB role without SELECT permission on policy_terms."""

    def __init__(self) -> None:
        super().__init__()
        self.rollbacks = 0

    async def execute(
        self,
        statement: Any,
        parameters: dict[str, Any] | None = None,
    ) -> _EmptyResult:
        sql = str(statement)
        self.statements.append((sql, parameters or {}))
        if "public.policy_terms" in sql and self.rollbacks == 0:
            raise SQLAlchemyError("permission denied")
        return _EmptyResult()

    async def rollback(self) -> None:
        self.rollbacks += 1


class _FakePolicies:
    """Return one configured user identity for manual authorization checks."""

    def __init__(self, identity: PublicUserIdentity | None) -> None:
        self.identity = identity

    async def get_user_identity(self, user_id: UUID) -> PublicUserIdentity | None:
        _ = user_id
        return self.identity


def test_hnsw_index_statement_selects_supported_vector_type() -> None:
    """Verify index casts match the vector and half-vector dimension limits."""
    model_id = uuid4()

    vector_statement = ChunkRepository.hnsw_index_statement(
        schema="ai_chat",
        embedding_model_id=model_id,
        dimensions=1536,
    )
    halfvec_statement = ChunkRepository.hnsw_index_statement(
        schema="ai_chat",
        embedding_model_id=model_id,
        dimensions=3072,
    )
    exact_only = ChunkRepository.hnsw_index_statement(
        schema="ai_chat",
        embedding_model_id=model_id,
        dimensions=4096,
    )

    assert vector_statement is not None and "vector(1536)" in vector_statement
    assert halfvec_statement is not None and "halfvec(3072)" in halfvec_statement
    assert exact_only is None


async def test_policy_search_sql_scopes_tenant_policy_and_revision() -> None:
    """Verify policy retrieval filters by tenant, policy, model, and selected revision."""
    fake_session = _FakeSession()
    repository = ChunkRepository(fake_session)  # type: ignore[arg-type]
    tenant_id = uuid4()
    policy_id = uuid4()
    source_id = uuid4()

    await repository.search(
        embedding=[0.0, 0.1],
        dimensions=2,
        embedding_model_id=uuid4(),
        tenant_id=tenant_id,
        policy_id=policy_id,
        source_id=source_id,
        query="deductible",
    )

    vector_sql, vector_params = fake_session.statements[0]
    assert "tenant_id = :tenant_id" in vector_sql
    assert "policy_id = :policy_id" in vector_sql
    assert "source_id = :source_id" in vector_sql
    assert vector_params["tenant_id"] == tenant_id
    assert vector_params["policy_id"] == policy_id
    assert vector_params["source_id"] == source_id


async def test_policy_metadata_query_joins_selected_revision_and_term_read_only() -> None:
    """Fetch structured values for exactly one policy/revision and its policy term."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]
    policy_id = uuid4()
    revision_id = uuid4()

    result = await repository.get_policy_metadata(
        policy_id=policy_id,
        revision_id=revision_id,
    )

    statement, _ = fake_session.statements[0]
    assert result is None
    assert "public.policies" in statement
    assert "public.policy_revisions" in statement
    assert "public.policy_terms" in statement
    assert "policy_revisions.id =" in statement
    assert "public.policy_terms.id = public.policy_revisions.policy_term_id" in statement


async def test_policy_metadata_retries_without_terms_when_read_role_cannot_access_them() -> None:
    """Keep metadata reads useful under grants limited to policy and revision tables."""
    fake_session = _TermsRestrictedSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]

    await repository.get_policy_metadata(policy_id=uuid4(), revision_id=uuid4())

    assert fake_session.rollbacks == 1
    assert len(fake_session.statements) == 2
    assert "public.policy_terms" in fake_session.statements[0][0]
    assert "public.policy_terms" not in fake_session.statements[1][0]


async def test_chunk_search_binds_query_and_caps_retrieval_limit() -> None:
    """Keep user text out of SQL and cap candidate counts to the supported maximum."""
    fake_session = _FakeSession()
    repository = ChunkRepository(fake_session)  # type: ignore[arg-type]
    hostile_query = "deductible'; DROP TABLE document_chunk; --"
    embedding_model_id = uuid4()

    await repository.search(
        embedding=[0.0, 0.1],
        dimensions=2,
        embedding_model_id=embedding_model_id,
        tenant_id=None,
        policy_id=None,
        query=hostile_query,
        limit=10_000,
    )

    vector_sql, vector_params = fake_session.statements[0]
    keyword_sql, keyword_params = fake_session.statements[1]
    assert hostile_query not in vector_sql
    assert hostile_query not in keyword_sql
    assert keyword_params["query"] == hostile_query
    assert vector_params["embedding_model_id"] == embedding_model_id
    assert vector_params["limit"] == 8


async def test_chunk_search_rejects_out_of_range_dimensions_and_limit() -> None:
    """Reject invalid vector dimensions and non-positive candidate limits."""
    repository = ChunkRepository(_FakeSession())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="embedding dimensions"):
        await repository.search(
            embedding=[0.0],
            dimensions=16_001,
            embedding_model_id=uuid4(),
            tenant_id=None,
            policy_id=None,
            query="query",
        )
    with pytest.raises(ValueError, match="positive integer"):
        await repository.search(
            embedding=[0.0],
            dimensions=1,
            embedding_model_id=uuid4(),
            tenant_id=None,
            policy_id=None,
            query="query",
            limit=0,
        )


async def test_management_staff_policy_query_is_buyer_scoped() -> None:
    """Verify management staff can only resolve policies for linked buyers."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]

    await repository.get_allowed_policy(
        user_id=uuid4(),
        user_type="2",
    )

    statement, _ = fake_session.statements[0]
    assert "public.agency_staffs" in statement
    assert "public.agency_policyholders" in statement
    assert "public.policies.policy_holder_id IN" in statement


async def test_super_admin_policy_query_uses_role_scoped_repository() -> None:
    """Keep super-admin access on the same public-schema policy repository path."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]

    await repository.get_allowed_policy(
        user_id=uuid4(),
        user_type="1",
    )

    statement, _ = fake_session.statements[0]
    assert "FROM public.policies" in statement
    assert "agency_staffs" not in statement
    assert "agency_policyholders" not in statement


async def test_policyholder_search_is_exact_and_active_only() -> None:
    """Resolve names through active policyholder rows before applying policy scopes."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]

    await repository.find_policyholders_by_name("Sarah Johnson")

    statement, _ = fake_session.statements[0]
    assert "CAST(public.users.type AS VARCHAR) =" in statement
    assert "public.users.deleted_at IS NULL" in statement
    assert "concat_ws" in statement


def test_name_and_revision_phrases_are_parsed_without_using_policy_term_years() -> None:
    """Read the named insured and explicit revision while ignoring a term year range."""
    message = (
        "give me the number of property for Sarah Johnson's policy revision 1 "
        "for policy term of 2026-2027"
    )

    holder_match = _POLICYHOLDER_NAME.search(message)
    revision_match = _REVISION_LABEL.search(message)

    assert holder_match is not None
    assert holder_match.group(1) == "Sarah Johnson"
    assert revision_match is not None
    assert revision_match.group(1) == "1"
    code_match = _POLICY_CODE.search(f"{message}; policy id is P-10-2026-3")
    assert code_match is not None
    assert code_match.group(0) == "P-10-2026-3"


def test_policyholder_name_parses_of_phrase_and_declaration_descriptor() -> None:
    """Do not absorb document wording into the insured's name or reuse prior context."""
    message = "give me only Total Property Premium of will smith amended declaration policy."

    holder_match = _POLICYHOLDER_NAME.search(message)

    assert holder_match is not None
    assert holder_match.group(1).lower() == "will smith"


def test_current_status_does_not_mean_select_a_different_latest_policy() -> None:
    """A follow-up asking for current status should keep the saved policy selection."""
    message = "also give me the policy id, revision version and effective date with current status"

    assert _LATEST_REQUEST.search(message) is None


def test_this_policy_reference_is_not_parsed_as_a_policyholder_name() -> None:
    """Resolve demonstrative follow-ups from saved context instead of searching for a person."""
    message = (
        "give me the policy id, effective dates and revision version with current state "
        "for this policy"
    )

    assert _POLICYHOLDER_NAME.search(message) is None


def test_policy_metadata_questions_are_recognized_without_embedding_fallback() -> None:
    """Recognize direct record-field requests and leave compound questions for RAG."""
    message = (
        "give me the policy id, effective dates and revision version with current state "
        "for this policy"
    )
    premium_message = (
        "give me only Total Property Premium of sarah johnson's amended declaration policy"
    )

    assert _requested_metadata_fields(message) == (
        "policy_id",
        "effective_dates",
        "revision",
        "current_state",
    )
    assert _requested_metadata_fields(premium_message) == ("total_property_premium",)
    assert _requested_metadata_fields("What is the policy status and why?") == ()


def test_policy_metadata_answer_uses_only_complete_requested_database_fields() -> None:
    """Format structured policy facts directly and defer missing fields to document RAG."""
    metadata = PolicyMetadata(
        policy_id=uuid4(),
        policy_code="P-10-2026-4",
        total_premium=Decimal("7970.00"),
        effective_date=datetime(2026, 10, 6),
        expiration_date=datetime(2027, 10, 6),
        status="ACTIVE",
        current_state="IN_FORCE",
        revision_id=uuid4(),
        revision_label="R1",
    )

    answer = _format_policy_metadata(
        metadata,
        ("policy_id", "effective_dates", "revision", "current_state"),
    )
    incomplete = _format_policy_metadata(
        PolicyMetadata(
            policy_id=metadata.policy_id,
            policy_code=metadata.policy_code,
            total_premium=metadata.total_premium,
            effective_date=None,
            expiration_date=None,
            status=None,
            current_state=None,
            revision_id=metadata.revision_id,
            revision_label=metadata.revision_label,
        ),
        ("effective_dates", "current_state"),
    )

    assert answer == (
        "Policy ID: P-10-2026-4\n"
        "Effective dates: 10/06/2026 – 10/06/2027\n"
        "Revision: R1\n"
        "Current state: In Force"
    )
    assert incomplete is None


async def test_policy_followup_reuses_saved_conversation_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route an underspecified policy follow-up through the saved authorized scope."""
    service = object.__new__(RagService)
    conversation = Conversation(
        user_id="user-1",
        policy_context={"policy_id": str(uuid4()), "revision_id": str(uuid4())},
    )
    calls: list[dict[str, Any]] = []

    async def prepare_policy_context(self: RagService, **kwargs: Any) -> Any:
        _ = self
        calls.append(kwargs)
        from app.services.rag_service import RagContext

        return RagContext(intent="personal", prompt_context="", citations=[])

    monkeypatch.setattr(RagService, "_prepare_policy_context", prepare_policy_context)

    await service.prepare_context(
        message="how much is it?",
        conversation=conversation,
        user_id="user-1",
        intent_hint="help",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert len(calls) == 1
    assert calls[0]["conversation"] is conversation


async def test_other_intent_gets_polite_scope_redirect_without_retrieval() -> None:
    """Keep unrelated requests conversational and direct users to supported topics."""
    service = object.__new__(RagService)
    context = await service.prepare_context(
        message="Tell me a joke",
        conversation=Conversation(user_id="user-1", policy_context={}),
        user_id="user-1",
        intent_hint="other",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.conversational is True
    assert context.fallback is None
    assert context.scope_notice is not None


async def test_generic_premium_question_without_policy_scope_asks_for_a_reference() -> None:
    """Do not guess a super-admin policy when a generic policy query has no selector."""
    service = object.__new__(RagService)
    service._policies = _NoMatchingPolicy()
    service._session = _CommitCounter()
    conversation = Conversation(user_id="user-1", policy_context={})

    context = await service.prepare_context(
        message="what is the premium?",
        conversation=conversation,
        user_id=str(uuid4()),
        intent_hint="help",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.intent == "personal"
    assert context.fallback is not None
    assert "Which policy would you like me to check?" in context.fallback


async def test_complete_policy_metadata_answer_skips_document_embedding() -> None:
    """Answer supported record fields from SQL without downloading or embedding the PDF."""
    service = object.__new__(RagService)
    policy_id = uuid4()
    holder_id = uuid4()
    revision_id = uuid4()
    service._policies = _CompletePolicyMetadata(
        policy_id=policy_id,
        holder_id=holder_id,
        revision_id=revision_id,
    )
    service._session = _CommitCounter()
    conversation = Conversation(user_id="user-1", policy_context={})

    context = await service._prepare_policy_context(
        message=(
            "give me the policy id, effective dates and revision version with current state "
            "for Sarah Johnson's amended declaration policy"
        ),
        conversation=conversation,
        user_id=str(uuid4()),
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.fallback == (
        "Policy ID: P-10-2026-4\n"
        "Effective dates: 10/06/2026 – 10/06/2027\n"
        "Revision: R1\n"
        "Current state: In Force"
    )
    assert context.citations[0]["source_type"] == "policy_database"
    assert service._session.commits == 1


async def test_named_holder_premium_question_routes_to_database_lookup() -> None:
    """A named insured and premium field must select the authorized policy path."""
    service = object.__new__(RagService)
    service._policies = _CompletePolicyMetadata(
        policy_id=uuid4(),
        holder_id=uuid4(),
        revision_id=uuid4(),
        holder_name="Jacob Duckett",
    )
    service._session = _CommitCounter()
    conversation = Conversation(user_id="user-1", policy_context={})

    context = await service.prepare_context(
        message="what is the total premium of jacob duckett",
        conversation=conversation,
        user_id=str(uuid4()),
        intent_hint="help",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.fallback == "Total Property Premium: $7,970.00"
    assert context.citations[0]["source_type"] == "policy_database"


async def test_failed_explicit_policy_selection_clears_old_scope_and_prompts_helpfully() -> None:
    """A failed new insured lookup clears prior scope and asks for a useful reference."""
    service = object.__new__(RagService)
    service._policies = _NoMatchingPolicy()
    service._session = _CommitCounter()
    conversation = Conversation(
        user_id="user-1",
        policy_context={"policy_id": str(uuid4()), "revision_id": str(uuid4())},
    )

    context = await service._prepare_policy_context(
        message="show policy for Will Smith",
        conversation=conversation,
        user_id=str(uuid4()),
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert conversation.policy_context == {}
    assert service._session.commits == 1
    assert context.fallback is not None
    assert "policy ID" in context.fallback


class _NoMatchingPolicy:
    """Minimal policy repository that authorizes identity but finds no named policy."""

    async def get_user_identity(self, user_id: UUID) -> PublicUserIdentity:
        _ = user_id
        return PublicUserIdentity(user_type="1", names=())

    async def find_policyholders_by_name(self, name: str) -> list[Any]:
        _ = name
        return []


class _CompletePolicyMetadata:
    """Supply one authorized policy and complete fields without external services."""

    def __init__(
        self,
        *,
        policy_id: UUID,
        holder_id: UUID,
        revision_id: UUID,
        holder_name: str = "Sarah Johnson",
    ) -> None:
        self.holder_name = holder_name
        self.policy = SimpleNamespace(
            id=policy_id,
            policy_code="P-10-2026-4",
            policy_holder_id=holder_id,
        )
        self.revision = SimpleNamespace(id=revision_id, revision_label="R1")
        self.metadata = PolicyMetadata(
            policy_id=policy_id,
            policy_code="P-10-2026-4",
            total_premium=Decimal("7970.00"),
            effective_date=datetime(2026, 10, 6),
            expiration_date=datetime(2027, 10, 6),
            status="ACTIVE",
            current_state="IN_FORCE",
            revision_id=revision_id,
            revision_label="R1",
        )

    async def get_user_identity(self, user_id: UUID) -> PublicUserIdentity:
        _ = user_id
        return PublicUserIdentity(user_type="1", names=())

    async def find_policyholders_by_name(self, full_name: str) -> list[Any]:
        assert full_name.casefold() == self.holder_name.casefold()
        return [SimpleNamespace(id=self.policy.policy_holder_id)]

    async def get_allowed_policy(self, **kwargs: Any) -> Any:
        _ = kwargs
        return self.policy

    async def get_revision(self, **kwargs: Any) -> Any:
        _ = kwargs
        return self.revision

    async def get_policy_metadata(self, **kwargs: Any) -> PolicyMetadata:
        _ = kwargs
        return self.metadata


class _CommitCounter:
    """Track persistence of a cleared conversation policy selection."""

    def __init__(self) -> None:
        self.commits = 0

    async def commit(self) -> None:
        self.commits += 1


async def test_revision_label_search_matches_human_readable_number() -> None:
    """Allow labels such as 'Revision 1' when a user asks for revision 1."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]

    await repository.get_revision(policy_id=uuid4(), revision_label="1")

    statement, _ = fake_session.statements[0]
    assert "revision_label ~*" in statement


async def test_public_user_enum_status_columns_are_cast_to_text() -> None:
    """Verify enum status fields are compared using PostgreSQL-compatible casts."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]

    await repository.get_user_identity(uuid4())

    statement, _ = fake_session.statements[0]
    assert "CAST(public.users.is_active AS VARCHAR)" in statement
    assert "CAST(public.users.is_block AS VARCHAR)" in statement


async def test_manual_authorization_rejects_management_staff() -> None:
    """Verify manual ingestion refuses non-super-admin database roles."""
    identity = PublicUserIdentity(user_type="2", names=())
    service = ManualIngestionService(
        session=None,  # type: ignore[arg-type]
        manuals=None,  # type: ignore[arg-type]
        chunks=None,  # type: ignore[arg-type]
        statuses=None,  # type: ignore[arg-type]
        policies=_FakePolicies(identity),  # type: ignore[arg-type]
        embedding=None,  # type: ignore[arg-type]
        vision_provider=None,  # type: ignore[arg-type]
        vision_config=None,  # type: ignore[arg-type]
    )

    with pytest.raises(AppError) as error:
        await service._require_super_admin("00000000-0000-0000-0000-000000000001")

    assert getattr(error.value, "code", None) == "FORBIDDEN"


def test_chunks_preserve_page_citation_references() -> None:
    """Verify chunks retain their source page and heading reference."""
    chunks: Sequence[tuple[str, int, str]] = chunks_from_pages(
        [(7, "DEDUCTIBLE\n\nThe deductible is $500.")],
    )

    assert chunks[0][1] == 7
    assert chunks[0][2] == "DEDUCTIBLE"
