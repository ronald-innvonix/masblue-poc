"""Verify authorization filters and variable-dimension RAG utilities."""

from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4

import pytest

from app.core.exceptions import AppError
from app.repositories.chunk_repo import ChunkRepository
from app.repositories.policy_repo import PolicyRepository, PublicUserIdentity
from app.services.manual_ingestion_service import ManualIngestionService
from app.utils.document_text import chunks_from_pages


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
