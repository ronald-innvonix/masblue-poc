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
from app.models.message import Message
from app.repositories.chunk_repo import ChunkRepository, RetrievedChunk
from app.repositories.policy_repo import (
    AgentPolicyCommission,
    ClaimSummary,
    PolicyMetadata,
    PolicyRepository,
    PublicUserIdentity,
)
from app.repositories.product_quote_repo import ProductQuoteRepository
from app.services.manual_ingestion_service import ManualIngestionService
from app.services.rag_service import (
    _LATEST_REQUEST,
    _PERSONAL_RECORD_QUERY,
    _POLICY_CODE,
    _POLICYHOLDER_NAME,
    _QUOTE_CODE,
    _RECENT_POLICY_ACTIVITY_QUERY,
    _REVISION_LABEL,
    RagContext,
    RagService,
    _agent_name_from_message,
    _format_policy_metadata,
    _normalize_policy_query,
    _policyholder_name_from_message,
    _requested_metadata_fields,
    _requested_policy_limit,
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
    ("message", "expected_status"),
    [
        ("Check the status of recent claims", None),
        ("Review recent claim activity across accounts", "review"),
    ],
)
async def test_recent_claims_question_uses_role_scoped_claim_lookup(
    message: str,
    expected_status: str | None,
) -> None:
    """Route recent-claims starters directly to authorized claim data, without a policy ID."""
    user_id = uuid4()

    class _RecentClaimsRepository:
        async def get_user_identity(self, requested_user_id: UUID) -> PublicUserIdentity:
            assert requested_user_id == user_id
            return PublicUserIdentity(user_type="1", names=())

        async def get_recent_claims(self, **kwargs: Any) -> list[ClaimSummary]:
            assert kwargs == {
                "user_id": user_id,
                "user_type": "1",
                    "claim_status": expected_status,
                "limit": 10,
            }
            return [
                ClaimSummary(
                    claim_code="CLM-15",
                    claim_type="property",
                    status="open",
                    policy_code="P-15-2026-4",
                    created_at=datetime(2026, 12, 20),
                )
            ]

    service = object.__new__(RagService)
    service._policies = _RecentClaimsRepository()
    context = await service._prepare_policy_context(
        message=message,
        conversation=Conversation(user_id=str(user_id), policy_context={}),
        user_id=str(user_id),
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.fallback is not None
    assert "Recent claim statuses (last 90 days)" in context.fallback
    assert "CLM-15" in context.fallback
    assert "P-15-2026-4" in context.fallback
    assert "Open" in context.fallback


async def test_recent_policy_activity_suggestion_uses_role_scoped_policy_list() -> None:
    """Resolve the admin suggestion as a portfolio query, not a policyholder name."""
    user_id = uuid4()

    class _RecentPolicyRepository:
        async def get_user_identity(self, requested_user_id: UUID) -> PublicUserIdentity:
            assert requested_user_id == user_id
            return PublicUserIdentity(user_type="1", names=())

        async def get_recent_policy_activity(self, **kwargs: Any) -> list[Any]:
            assert kwargs == {"user_id": user_id, "user_type": "1", "limit": 10}
            return [
                SimpleNamespace(
                    policy_code="P-RECENT-1",
                    status="ACTIVE",
                    created_at=datetime(2026, 12, 20),
                )
            ]

    message = "Review recent policy activity across users"
    assert _policyholder_name_from_message(message) is None
    service = object.__new__(RagService)
    service._policies = _RecentPolicyRepository()
    context = await service.prepare_context(
        message=message,
        conversation=Conversation(user_id=str(user_id), policy_context={}),
        user_id=str(user_id),
        intent_hint="personal",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.fallback is not None
    assert "Most recently recorded policies (up to 10)" in context.fallback
    assert "P-RECENT-1" in context.fallback
    assert "Active" in context.fallback


@pytest.mark.parametrize(
    ("message", "expected_limit", "user_type"),
    [
        ("give me list of last 5 purchased polices", 5, "1"),
        ("Could you please show my last five policies?", 5, "4"),
        ("LIST MY LAST 3 POLICIES NOW!!!", 3, "2"),
        ("Please list the five most recent purchased policies", 5, "3"),
    ],
)
async def test_recent_policy_lists_are_tone_and_typo_tolerant(
    message: str,
    expected_limit: int,
    user_type: str,
) -> None:
    """Keep natural, polite, forceful and mildly misspelled list requests on the same path."""
    user_id = uuid4()
    seen_limits: list[int] = []

    class _RecentPolicyRepository:
        async def get_user_identity(self, requested_user_id: UUID) -> PublicUserIdentity:
            assert requested_user_id == user_id
            return PublicUserIdentity(user_type=user_type, names=())

        async def get_recent_policy_activity(self, **kwargs: Any) -> list[Any]:
            assert kwargs["user_id"] == user_id
            assert kwargs["user_type"] == user_type
            seen_limits.append(kwargs["limit"])
            return [
                SimpleNamespace(
                    policy_code="P-RECENT-1",
                    status="ACTIVE",
                    created_at=datetime(2026, 12, 20),
                )
            ]

    normalized = _normalize_policy_query(message)
    assert _RECENT_POLICY_ACTIVITY_QUERY.search(normalized)
    assert _requested_policy_limit(normalized) == expected_limit

    service = object.__new__(RagService)
    service._policies = _RecentPolicyRepository()
    context = await service.prepare_context(
        message=message,
        conversation=Conversation(user_id=str(user_id), policy_context={}),
        user_id=str(user_id),
        intent_hint="personal",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.fallback is not None
    assert f"up to {expected_limit}" in context.fallback
    assert "P-RECENT-1" in context.fallback
    assert seen_limits == [expected_limit]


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


async def test_policy_type_family_search_uses_columns_defined_by_recursive_cte() -> None:
    """Use the recursive CTE's ancestor columns when matching type versions."""
    session = _FakeSession()

    await ProductQuoteRepository(session).find_policy_types(
        search="homeowners",
        user_type="1",
    )

    statement = session.statements[0][0]
    assert "matched_tree.root_id" not in statement
    assert "matched_tree.ancestor_id = root_map.root_id" in statement
    assert "matched_tree.parent_id IS NULL" in statement


@pytest.mark.parametrize(
    ("message", "holder_name"),
    [
        ("Which policy type does jacob duckett has purchased?", "jacob duckett"),
        ("Which policy types has Will Smith purchased?", "Will Smith"),
        ("Which policy types has Will Smith purchased in 2026?", "Will Smith"),
        ("Give me list of polices purchased by Will Smith", "Will Smith"),
        ("Give me list of policies purchased by Will Smith in 2026", "Will Smith"),
        ("Find Will Smith’s policies that were active in 2026.", "Will Smith"),
    ],
)
async def test_policyholder_portfolio_questions_use_the_authorized_policy_path(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
    holder_name: str,
) -> None:
    """Keep natural policy portfolio questions on the authorized lookup path."""
    assert _policyholder_name_from_message(message) == holder_name
    service = object.__new__(RagService)
    calls: list[str] = []

    async def prepare_policy_context(self: RagService, **kwargs: Any) -> RagContext:
        _ = self, kwargs
        calls.append("policy")
        return RagContext(intent="personal", prompt_context="", citations=[])

    async def prepare_product_context(self: RagService, **kwargs: Any) -> RagContext:
        _ = self, kwargs
        calls.append("product")
        return RagContext(intent="product", prompt_context="", citations=[])

    monkeypatch.setattr(RagService, "_prepare_policy_context", prepare_policy_context)
    monkeypatch.setattr(RagService, "_prepare_product_context", prepare_product_context)

    context = await service.prepare_context(
        message=message,
        conversation=Conversation(user_id="user-1", policy_context={}),
        user_id="user-1",
        intent_hint="personal",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.intent == "personal"
    assert calls == ["policy"]


@pytest.mark.parametrize(
    "message",
    [
        "What did he choose?",
        "Does she have any claims?",
        "Which types have they purchased?",
    ],
)
async def test_person_pronoun_followups_reuse_the_selected_holder_context(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    """Resolve person pronouns only through the selected conversation policyholder."""
    service = object.__new__(RagService)
    conversation = Conversation(
        user_id="user-1",
        policy_context={
            "selected_holder_id": str(uuid4()),
            "selected_holder_name": "Will Smith",
        },
    )
    calls: list[str] = []

    async def prepare_policy_context(self: RagService, **kwargs: Any) -> RagContext:
        _ = self, kwargs
        calls.append("policy")
        return RagContext(intent="personal", prompt_context="", citations=[])

    monkeypatch.setattr(RagService, "_prepare_policy_context", prepare_policy_context)

    context = await service.prepare_context(
        message=message,
        conversation=conversation,
        user_id="user-1",
        intent_hint="help",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.intent == "personal"
    assert calls == ["policy"]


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


@pytest.mark.parametrize(
    ("user_type", "scope_fragment"),
    [
        ("1", "AND TRUE"),
        ("2", "public.agency_policyholders"),
        ("3", "p.agent_id IN"),
        ("4", "p.policy_holder_id = :user_id"),
    ],
)
async def test_recent_claim_query_enforces_the_callers_role_scope(
    user_type: str,
    scope_fragment: str,
) -> None:
    """Apply role access and a bounded 90-day window to recent claims."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]
    user_id = uuid4()

    await repository.get_recent_claims(
        user_id=user_id,
        user_type=user_type,
        claim_status="open",
    )

    statement, params = fake_session.statements[0]
    assert "FROM public.claims claim" in statement
    assert "claim.created_at >= NOW() - INTERVAL '90 days'" in statement
    assert scope_fragment in statement
    assert "claim_status" in params
    assert params["user_id"] == user_id
    assert params["limit"] == 10


async def test_policyholder_search_is_exact_and_active_only() -> None:
    """Resolve names through active policyholder rows before applying policy scopes."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]

    await repository.find_policyholders_by_name("Sarah Johnson")

    statement, _ = fake_session.statements[0]
    assert "CAST(public.users.type AS VARCHAR) =" in statement
    assert "public.users.deleted_at IS NULL" in statement
    assert "concat_ws" in statement


@pytest.mark.parametrize(
    ("message", "agent_name"),
    [
        ("Show agent Will Smith's policy commission", "Will Smith"),
        ("What are Will Smith's commissions?", "Will Smith"),
        ("List commissions for agent Jacob Duckett", "Jacob Duckett"),
        ("How much commission for Jacob Duckett in 2026?", "Jacob Duckett"),
    ],
)
def test_agent_commission_queries_extract_agent_name(message: str, agent_name: str) -> None:
    assert _agent_name_from_message(message) == agent_name


async def test_agent_commission_repository_is_super_admin_only() -> None:
    session = _FakeSession()
    repository = PolicyRepository(session)  # type: ignore[arg-type]

    assert (
        await repository.find_agent_policy_commissions(user_type="4", agent_name="Will Smith") == []
    )
    assert session.statements == []

    assert (
        await repository.find_agent_policy_commissions(
            user_type="1", agent_name="Will Smith", created_year=2026
        )
        == []
    )
    statement, parameters = session.statements[0]
    for table in (
        "public.policies",
        "public.agency_staffs",
        "public.users",
        "public.policy_type_agencies",
        "public.policy_revisions",
        "public.billing_records",
        "public.billing_record_amounts",
        "public.bills",
    ):
        assert table in statement
    assert "staff.id = policy.agent_id" in statement
    assert "rule.policy_type_id = root.root_policy_type_id" in statement
    assert "CAST(:agent_user_id AS UUID) IS NULL" in statement
    assert "CAST(:policy_code AS TEXT) IS NULL" in statement
    assert "CAST(:created_year AS INTEGER) IS NULL" in statement
    assert "bill.status = 2" in statement
    assert "bill.bill_origin IN (4, 5, 6)" in statement
    assert parameters["created_year"] == 2026
    assert parameters["limit"] == 30

    await repository.find_agent_policy_commissions(user_type="1", policy_code="P-09-2026-15")
    policy_query, policy_parameters = session.statements[1]
    assert "CAST(:agent_user_id AS UUID) IS NULL" in policy_query
    assert policy_parameters["agent_user_id"] is None
    assert policy_parameters["policy_code"] == "P-09-2026-15"


async def test_agent_commission_context_denies_non_admins() -> None:
    class NonAdminPolicies:
        async def get_user_identity(self, user_id: UUID) -> PublicUserIdentity:
            _ = user_id
            return PublicUserIdentity(user_type="4", names=())

        async def find_agent_policy_commissions(self, **kwargs: Any) -> list[Any]:
            raise AssertionError("non-admin commission data must not be queried")

    class Session:
        async def commit(self) -> None:
            return None

    service = object.__new__(RagService)
    service._policies = NonAdminPolicies()
    service._session = Session()
    context = await service._prepare_agent_commission_context(
        message="Show agent Will Smith's commission",
        conversation=Conversation(user_id=str(uuid4()), policy_context={}),
        user_id=str(uuid4()),
    )

    assert context.fallback == "Agent commission details are available only to super admins."
    assert context.citations == []


async def test_agent_commission_context_formats_policy_codes_and_total() -> None:
    agent_user_id = uuid4()
    commission_row = AgentPolicyCommission(
        agent_id=agent_user_id,
        agent_name="Will Smith",
        producer_number="AG-101",
        agency_name="Example Agency",
        policy_code="P-11-2026-4",
        policy_type="Homeowners",
        effective_date=None,
        commissionable_amount=Decimal("594.00"),
        commission_type="PERCENTAGE",
        commission_value=Decimal("10"),
        commission_amount=Decimal("59.40"),
    )

    class AdminPolicies:
        async def get_user_identity(self, user_id: UUID) -> PublicUserIdentity:
            _ = user_id
            return PublicUserIdentity(user_type="1", names=())

        async def find_agent_policy_commissions(self, **kwargs: Any) -> list[Any]:
            assert kwargs["agent_name"] == "Will Smith"
            assert kwargs["user_type"] == "1"
            return [commission_row]

    class Session:
        async def commit(self) -> None:
            return None

    service = object.__new__(RagService)
    service._policies = AdminPolicies()
    service._session = Session()
    context = await service._prepare_agent_commission_context(
        message="Show agent Will Smith's commission",
        conversation=Conversation(user_id=str(uuid4()), policy_context={}),
        user_id=str(uuid4()),
    )

    assert "P-11-2026-4" in (context.fallback or "")
    assert "**Total commission:** $59.40" in (context.fallback or "")
    assert str(agent_user_id) not in (context.fallback or "")
    assert context.citations[0]["policy_code"] == "P-11-2026-4"
    assert str(agent_user_id) not in str(context.citations)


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


def test_bare_r_revision_label_is_recognized() -> None:
    """Allow concise references such as 'R1 quotation' to select that revision."""
    match = _REVISION_LABEL.search("summarize the R1 quotation")

    assert match is not None
    assert next(group for group in match.groups() if group) == "R1"


async def test_policy_document_search_can_be_limited_to_visible_related_files() -> None:
    """Constrain policy chunk search to the authorized revision document IDs."""
    session = _FakeSession()
    repository = ChunkRepository(session)  # type: ignore[arg-type]
    document_ids = [uuid4(), uuid4()]

    await repository.search(
        embedding=[0.1, 0.2],
        dimensions=2,
        embedding_model_id=uuid4(),
        tenant_id=uuid4(),
        policy_id=uuid4(),
        source_ids=document_ids,
        query="R1 quotation",
    )

    assert len(session.statements) == 2
    for statement, parameters in session.statements:
        assert "source_id IN" in statement
        assert parameters["source_ids"] == document_ids


def test_policy_chunks_preserve_their_related_document_labels() -> None:
    """Expose quotation or questionnaire labels with retrieved document passages."""
    service = object.__new__(RagService)
    service._settings = SimpleNamespace(rag_min_similarity=0.6)
    policy_id = uuid4()
    revision_id = uuid4()
    policy = SimpleNamespace(id=policy_id, policy_code="P-09-2026-20")
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        source_type="policy_document",
        source_id=uuid4(),
        chunk_text="Quoted property coverage and estimated receipts.",
        section_ref=None,
        page_number=1,
        metadata={"doc_code": "quotation", "document_name": "R1 Quotation.pdf"},
        semantic_similarity=0.91,
    )

    context = service._format_context(
        "personal",
        [chunk],
        policy=policy,
        revision_id=revision_id,
        revision_label="R1",
    )

    assert "quotation — R1 Quotation.pdf" in context.prompt_context
    assert context.citations[0]["doc_code"] == "quotation"
    assert context.citations[0]["document_name"] == "R1 Quotation.pdf"


def test_retrieval_query_uses_recent_question_from_same_policy_revision() -> None:
    """Resolve short policy follow-ups against their prior user question, within scope."""
    policy_id = str(uuid4())
    revision_id = str(uuid4())
    history = [
        Message(role="user", content="Summarize the R1 quotation"),
        Message(
            role="assistant",
            content="The quotation covers property risks.",
            intent="personal",
            citations=[{"policy_id": policy_id, "revision_id": revision_id}],
        ),
        Message(role="user", content="Give me the Quote ID for that revision"),
    ]

    query = RagService._contextual_retrieval_query(
        "Give me the Quote ID for that revision",
        history,
        intent="personal",
        policy_id=UUID(policy_id),
        revision_id=UUID(revision_id),
    )

    assert "Summarize the R1 quotation" in query
    assert "Quote ID" in query


def test_retrieval_query_does_not_borrow_from_a_different_policy() -> None:
    """Prevent follow-up retrieval from picking another policy's prior topic."""
    history = [
        Message(role="user", content="Summarize Sarah's policy quotation"),
        Message(
            role="assistant",
            content="Sarah's quotation summary.",
            intent="personal",
            citations=[{"policy_id": str(uuid4()), "revision_id": str(uuid4())}],
        ),
        Message(role="user", content="Give me the Quote ID for that revision"),
    ]

    query = RagService._contextual_retrieval_query(
        "Give me the Quote ID for that revision",
        history,
        intent="personal",
        policy_id=uuid4(),
        revision_id=uuid4(),
    )

    assert query == "Give me the Quote ID for that revision"


def test_policyholder_name_parses_of_phrase_and_declaration_descriptor() -> None:
    """Do not absorb document wording into the insured's name or reuse prior context."""
    message = "give me only Total Property Premium of will smith amended declaration policy."

    holder_match = _POLICYHOLDER_NAME.search(message)

    assert holder_match is not None
    assert holder_match.group(1).lower() == "will smith"


@pytest.mark.parametrize(
    "message",
    [
        "give me policy details",
        "give me policy type",
        "Could you show me the policy details?",
        "What are the policy details?",
        "Can you tell me more about the selected policy?",
        "Now give me the policy summary",
        "give me Quote ID for the above revision r1 for which you gave details",
        "give me Quote ID for revision R1",
    ],
)
def test_policyholder_matcher_does_not_treat_imperatives_as_names(message: str) -> None:
    """Keep generic follow-ups from being mistaken for a new policyholder selector."""
    assert _POLICYHOLDER_NAME.search(message) is None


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


def test_policy_type_and_available_fields_parse_as_a_partial_metadata_request() -> None:
    """Recognize supported record fields while allowing policy type to be unavailable."""
    message = "give me the policy type, id effective dates as well as revision version"

    assert _requested_metadata_fields(message) == (
        "policy_id",
        "effective_dates",
        "revision",
    )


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
        quote_code="Q-11-2026-15",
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
        "- **Policy ID:** P-10-2026-4\n"
        "- **Effective dates:** 10/06/2026 – 10/06/2027\n"
        "- **Revision:** R1\n"
        "- **Current state:** In Force"
    )
    assert incomplete is None


def test_quote_reference_uses_business_code_and_never_matches_plain_quote_word() -> None:
    """Recognize INVX quote codes without treating prose or UUIDs as quote references."""
    code = _QUOTE_CODE.search("What is the premium for quote Q-11-2026-15?")

    assert code is not None
    assert code.group(0) == "Q-11-2026-15"
    assert _QUOTE_CODE.search("What does this policy quote form ask?") is None
    assert _QUOTE_CODE.search("Quote ID: 91407e45-6242-45b0-aa05-59386053fa7f") is None


async def test_status_and_premium_by_quote_code_use_quote_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route a human-facing quote code to role-scoped quote lookup."""
    service = object.__new__(RagService)
    calls: list[str] = []

    async def prepare_quote_context(self: RagService, **kwargs: Any) -> RagContext:
        _ = self, kwargs
        calls.append("quote")
        return RagContext(intent="quote", prompt_context="", citations=[])

    monkeypatch.setattr(RagService, "_prepare_quote_context", prepare_quote_context)
    context = await service.prepare_context(
        message="What is the status and premium of quote Q-11-2026-15?",
        conversation=Conversation(user_id="user-1", policy_context={}),
        user_id="user-1",
        intent_hint="help",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.intent == "quote"
    assert calls == ["quote"]


@pytest.mark.parametrize(
    "message",
    [
        "how much is it?",
        "give me policy details",
        "Could you show me the policy details?",
        "What are the policy details?",
        "Can you tell me more about the selected policy?",
        "Now give me the policy summary",
        (
            "What questions does this policy quote form ask, and which forms or templates "
            "are linked to it?"
        ),
        (
            "What questions does this policy P-11-2026-4 quote form ask, and which forms or "
            "templates are linked to it?"
        ),
    ],
)
async def test_policy_followup_reuses_saved_conversation_selection(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    """Route an underspecified policy follow-up through the saved authorized scope."""
    service = object.__new__(RagService)
    conversation = Conversation(
        user_id="user-1",
        policy_context=(
            {}
            if _POLICY_CODE.search(message)
            else {"policy_id": str(uuid4()), "revision_id": str(uuid4())}
        ),
    )
    calls: list[dict[str, Any]] = []

    async def prepare_policy_context(self: RagService, **kwargs: Any) -> Any:
        _ = self
        calls.append(kwargs)
        from app.services.rag_service import RagContext

        return RagContext(intent="personal", prompt_context="", citations=[])

    monkeypatch.setattr(RagService, "_prepare_policy_context", prepare_policy_context)

    await service.prepare_context(
        message=message,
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
        # Even a misclassified help label must not send an obvious joke request to RAG.
        intent_hint="help",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.conversational is True
    assert context.fallback is None
    assert context.scope_notice is not None


async def test_empty_help_retrieval_uses_polite_generated_reply_path() -> None:
    """Avoid a blunt fixed no-result reply when no help chunk supports the request."""
    service = object.__new__(RagService)
    context = service._format_context("help", [])

    assert context.conversational is True
    assert context.fallback is None
    assert context.scope_notice is not None


async def test_generic_policy_question_without_matches_explains_no_records() -> None:
    """Give a grounded no-records answer rather than asking for an arbitrary policy ID."""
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
    assert "I couldn’t find an accessible policy" in context.fallback


@pytest.mark.parametrize(
    "message",
    ["Can you tell me about my policies?", "What have I purchased?"],
)
async def test_generic_super_admin_policy_question_shows_recent_authorized_choices(
    message: str,
) -> None:
    """Resolve an open-ended policy request into recent choices within the admin's scope."""
    user_id = uuid4()
    holder_ids = [uuid4(), uuid4()]
    policies = [
        SimpleNamespace(
            id=uuid4(),
            policy_holder_id=holder_id,
            policy_code=f"P-CHOICE-{index}",
            status="ACTIVE",
            effective_date=datetime(2026, 1, index),
            expiry_date=datetime(2027, 1, index),
        )
        for index, holder_id in enumerate(holder_ids, start=1)
    ]

    class _ScopedPolicies:
        async def get_user_identity(self, requested_user_id: UUID) -> PublicUserIdentity:
            if requested_user_id == user_id:
                return PublicUserIdentity(user_type="1", names=())
            holder_number = holder_ids.index(requested_user_id) + 1
            return PublicUserIdentity(user_type="4", names=(f"Holder {holder_number}",))

        async def find_allowed_policies(self, **kwargs: Any) -> list[Any]:
            assert kwargs["user_id"] == user_id
            assert kwargs["user_type"] == "1"
            assert kwargs["newest_first"] is True
            return policies

    service = object.__new__(RagService)
    service._policies = _ScopedPolicies()
    service._session = _CommitCounter()
    assert _PERSONAL_RECORD_QUERY.search(message) or "policies" in message
    context = await service.prepare_context(
        message=message,
        conversation=Conversation(user_id=str(user_id), policy_context={}),
        user_id=str(user_id),
        intent_hint="personal",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.fallback is not None
    assert "I found several matching policies" in context.fallback
    assert "P-CHOICE-1" in context.fallback
    assert "P-CHOICE-2" in context.fallback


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
        "- **Policy ID:** P-10-2026-4\n"
        "- **Effective dates:** 10/06/2026 – 10/06/2027\n"
        "- **Revision:** R1\n"
        "- **Current state:** In Force"
    )
    assert context.citations[0]["source_type"] == "policy_database"
    assert service._session.commits == 1


async def test_quote_id_followup_returns_the_friendly_quote_code() -> None:
    """Resolve a policy revision's internal quote UUID to its user-facing quote code."""
    service = object.__new__(RagService)
    policy_id = uuid4()
    holder_id = uuid4()
    revision_id = uuid4()
    repository = _CompletePolicyMetadata(
        policy_id=policy_id,
        holder_id=holder_id,
        revision_id=revision_id,
        holder_name="Will Smith",
    )
    service._policies = repository
    service._session = _CommitCounter()

    class _QuoteCodeLookup:
        async def find_quotes(self, **kwargs: Any) -> list[Any]:
            assert kwargs["quote_id"] == repository.metadata.quote_id
            assert kwargs["user_type"] == "1"
            return [SimpleNamespace(quote_code="Q-11-2026-15")]

    service._products = _QuoteCodeLookup()
    context = await service._prepare_policy_context(
        message="Give me the quote ID for Will Smith’s policy P-10-2026-4",
        conversation=Conversation(user_id="user-1", policy_context={}),
        user_id=str(uuid4()),
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.fallback == "- **Quote ID:** Q-11-2026-15"


def test_policy_document_context_includes_structured_dates_and_premium() -> None:
    """Keep SQL-backed policy facts available alongside declaration excerpts."""
    policy_id = uuid4()
    holder_id = uuid4()
    revision_id = uuid4()
    repository = _CompletePolicyMetadata(
        policy_id=policy_id,
        holder_id=holder_id,
        revision_id=revision_id,
    )
    service = object.__new__(RagService)
    context = service._include_policy_identity(
        RagContext(
            intent="personal",
            prompt_context="[C1] Declaration excerpt about covered property.",
            citations=[{"citation_id": "C1", "source_type": "policy_document"}],
        ),
        policy=repository.policy,
        revision_id=revision_id,
        revision_label="R1",
        policyholder_name="Sarah Johnson",
        metadata=repository.metadata,
    )

    assert "Effective dates: 10/06/2026 – 10/06/2027" in context.prompt_context
    assert "Total property premium: $7,970.00" in context.prompt_context
    assert "[C2] Declaration excerpt about covered property." in context.prompt_context
    assert context.citations[0]["fields"] == [
        "policyholder",
        "policy_id",
        "revision",
        "effective_dates",
        "total_property_premium",
        "policy_status",
        "current_state",
    ]


def test_policy_record_context_can_answer_when_declaration_is_missing() -> None:
    """Use available authorized record fields if no visible declaration is available."""
    policy_id = uuid4()
    holder_id = uuid4()
    revision_id = uuid4()
    repository = _CompletePolicyMetadata(
        policy_id=policy_id,
        holder_id=holder_id,
        revision_id=revision_id,
    )
    service = object.__new__(RagService)
    context = service._include_policy_identity(
        RagContext(
            intent="personal",
            prompt_context="",
            citations=[],
            fallback="I could not find a visible declaration.",
        ),
        policy=repository.policy,
        revision_id=revision_id,
        revision_label="R1",
        policyholder_name="Sarah Johnson",
        metadata=repository.metadata,
    )

    assert context.fallback is None
    assert context.citations[0]["citation_id"] == "C1"
    assert "Effective dates: 10/06/2026 – 10/06/2027" in context.prompt_context
    assert "Total property premium: $7,970.00" in context.prompt_context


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

    assert context.fallback == "- **Total Property Premium:** $7,970.00"
    assert context.citations[0]["source_type"] == "policy_database"


async def test_r1_quotation_question_selects_revision_and_matching_document_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the requested revision and search every visible file attached to it."""
    policy_id = uuid4()
    holder_id = uuid4()
    r1_id = uuid4()
    r3_id = uuid4()
    policies = _CompletePolicyMetadata(
        policy_id=policy_id,
        holder_id=holder_id,
        revision_id=r1_id,
        holder_name="Will Smith",
    )
    quotation = SimpleNamespace(
        id=uuid4(),
        name="R1 Quotation.pdf",
        doc_code="quotation",
        file_path="policies/r1-quotation.pdf",
    )
    questionnaire = SimpleNamespace(
        id=uuid4(),
        name="R1 Questionnaire.pdf",
        doc_code="questionnaire",
        file_path="policies/r1-questionnaire.pdf",
    )
    policies.documents = [quotation, questionnaire]

    class _Embedding:
        dimensions = 2
        model_id = uuid4()
        distance_metric = "cosine"

        async def embed_query(self, query: str) -> list[float]:
            assert "quotation" in query.lower()
            return [0.1, 0.2]

    class _Chunks:
        async def search(self, **kwargs: Any) -> list[RetrievedChunk]:
            assert set(kwargs["source_ids"]) == {quotation.id}
            return [
                RetrievedChunk(
                    chunk_id=uuid4(),
                    source_type="policy_document",
                    source_id=quotation.id,
                    chunk_text="The quotation offers property coverage with estimated receipts.",
                    section_ref="Quotation summary",
                    page_number=1,
                    metadata={},
                    semantic_similarity=0.91,
                )
            ]

    indexed_ids: list[UUID] = []

    async def download_document(self: RagService, file_path: str) -> bytes:
        _ = self
        assert file_path.startswith("policies/")
        return b"%PDF-1.7 test file"

    async def ensure_vectors(self: RagService, **kwargs: Any) -> None:
        _ = self
        indexed_ids.append(kwargs["document_id"])

    monkeypatch.setattr(RagService, "_download_document", download_document)
    monkeypatch.setattr(RagService, "_ensure_policy_vectors", ensure_vectors)
    service = object.__new__(RagService)
    service._policies = policies
    service._session = _CommitCounter()
    service._embedding = _Embedding()
    service._chunks = _Chunks()
    service._settings = SimpleNamespace(rag_min_similarity=0.6)
    conversation = Conversation(
        user_id="user-1",
        policy_context={"policy_id": str(policy_id), "revision_id": str(r3_id)},
    )

    context = await service._prepare_policy_context(
        message="i want to know about the R1 quotation, give me a short summary of the quotation",
        conversation=conversation,
        user_id=str(uuid4()),
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert policies.requested_revision_label == "R1"
    assert set(indexed_ids) == {quotation.id}
    assert conversation.policy_context["revision_id"] == str(r1_id)
    assert "The quotation offers property coverage" in context.prompt_context
    assert context.citations[1]["doc_code"] == "quotation"


async def test_quote_id_followup_keeps_saved_policy_and_explicit_revision() -> None:
    """Do not treat a relative phrase as a new policyholder or lose R1 context."""
    policy_id = uuid4()
    r1_id = uuid4()
    r3_id = uuid4()
    service = object.__new__(RagService)
    service._policies = _CompletePolicyMetadata(
        policy_id=policy_id,
        holder_id=uuid4(),
        revision_id=r1_id,
        holder_name="Will Smith",
    )
    repository = service._policies
    service._session = _CommitCounter()

    class _QuoteCodeLookup:
        async def find_quotes(self, **kwargs: Any) -> list[Any]:
            assert kwargs["quote_id"] == repository.metadata.quote_id
            return [SimpleNamespace(quote_code="Q-11-2026-15")]

    service._products = _QuoteCodeLookup()
    conversation = Conversation(
        user_id="user-1",
        policy_context={"policy_id": str(policy_id), "revision_id": str(r3_id)},
    )
    message = "give me Quote ID for the above revision r1 for which you gave details"

    context = await service.prepare_context(
        message=message,
        conversation=conversation,
        user_id=str(uuid4()),
        intent_hint="personal",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert _POLICYHOLDER_NAME.search(message) is None
    assert service._policies.requested_revision_label == "r1"
    assert conversation.policy_context["policy_id"] == str(policy_id)
    assert conversation.policy_context["revision_id"] == str(r1_id)
    assert context.fallback == ("- **Quote ID:** Q-11-2026-15\n- **Revision:** R1")
    assert context.citations[0]["source_type"] == "policy_database"


async def test_policy_fields_followup_uses_saved_policy_and_reports_unavailable_type() -> None:
    """Answer structured follow-up fields from the selected policy without losing context."""
    service = object.__new__(RagService)
    policy_id = uuid4()
    revision_id = uuid4()
    service._policies = _CompletePolicyMetadata(
        policy_id=policy_id,
        holder_id=uuid4(),
        revision_id=revision_id,
    )
    service._session = _CommitCounter()
    conversation = Conversation(
        user_id="user-1",
        policy_context={"policy_id": str(policy_id), "revision_id": str(revision_id)},
    )

    context = await service.prepare_context(
        message="give me the policy type, id effective dates as well as revision version",
        conversation=conversation,
        user_id=str(uuid4()),
        intent_hint="personal",
        policy_id=None,
        revision_id=None,
        revision_label=None,
    )

    assert context.fallback == (
        "- **Policy ID:** P-10-2026-4\n"
        "- **Effective dates:** 10/06/2026 – 10/06/2027\n"
        "- **Revision:** R1\n"
        "- **Policy type:** I couldn’t verify this from the policy record available to me."
    )
    assert context.citations[0]["fields"] == ["policy_id", "effective_dates", "revision"]
    assert conversation.policy_context["policy_id"] == str(policy_id)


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
        quote_id = uuid4()
        self.revision = SimpleNamespace(
            id=revision_id,
            revision_label="R1",
            quote_id=quote_id,
        )
        self.requested_revision_label: str | None = None
        self.documents: list[Any] = []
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
            quote_id=quote_id,
        )

    async def get_user_identity(self, user_id: UUID) -> PublicUserIdentity:
        names = (self.holder_name,) if user_id == self.policy.policy_holder_id else ()
        return PublicUserIdentity(user_type="1", names=names)

    async def find_policyholders_by_name(self, full_name: str) -> list[Any]:
        assert full_name.casefold() == self.holder_name.casefold()
        return [SimpleNamespace(id=self.policy.policy_holder_id)]

    async def get_allowed_policy(self, **kwargs: Any) -> Any:
        _ = kwargs
        return self.policy

    async def get_revision(self, **kwargs: Any) -> Any:
        self.requested_revision_label = kwargs.get("revision_label")
        return self.revision

    async def get_policy_metadata(self, **kwargs: Any) -> PolicyMetadata:
        _ = kwargs
        return self.metadata

    async def get_policy_insights(self, **kwargs: Any) -> None:
        _ = kwargs
        return None

    async def get_visible_policy_documents(self, **kwargs: Any) -> list[Any]:
        _ = kwargs
        return self.documents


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


async def test_visible_policy_documents_include_related_file_types() -> None:
    """Select all visible files for a revision without limiting the query to declarations."""
    fake_session = _FakeSession()
    repository = PolicyRepository(fake_session)  # type: ignore[arg-type]

    await repository.get_visible_policy_documents(policy_id=uuid4(), revision_id=uuid4())

    statement, _ = fake_session.statements[0]
    assert "public.policy_documents.doc_code =" not in statement
    assert "is_visible_for_policyholder IS true" in statement
    assert "deleted_at IS NULL" in statement
    assert "public.policy_documents.policy_revision_id =" in statement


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
