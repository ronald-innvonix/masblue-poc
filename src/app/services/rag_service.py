"""Resolve trusted document context and retrieve tenant-scoped RAG evidence."""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urljoin, urlsplit
from uuid import UUID

import httpx
import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    ServiceConfigurationError,
    UnauthorizedError,
)
from app.llm.base import LLMProvider, ModelConfig
from app.models.conversation import Conversation
from app.models.public_policy import PublicPolicy
from app.repositories.chunk_repo import ChunkRepository, RetrievedChunk
from app.repositories.manual_document_repo import ManualDocumentRepository, ManualDocumentSummary
from app.repositories.policy_repo import PolicyRepository
from app.repositories.vector_status_repo import VectorStatusRepository
from app.services.embedding_service import EmbeddingService
from app.utils.document_text import chunks_from_pages, count_tokens, pdf_pages, redact_pii

logger = structlog.get_logger(__name__)
_PERSONAL_TERMS = re.compile(
    r"\b(my policy|my coverage|my deductible|my declaration|my premium|policy number|"
    r"policy|coverage|deductible|endorsement|declaration|revision|claim|insured)\b",
    re.IGNORECASE,
)
_HELP_TERMS = re.compile(r"\b(help|how do i|manual|screen|dashboard|navigate)\b", re.IGNORECASE)
_POLICY_CODE = re.compile(r"\bP-[A-Z0-9]+(?:-[A-Z0-9]+){1,4}\b", re.IGNORECASE)
_REVISION_LABEL = re.compile(r"\b(?:revision|rev(?:ision)?\s*)?(R\d+|\d+)\b", re.IGNORECASE)
_LATEST_REQUEST = re.compile(r"\b(latest|newest|current|most recent)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RagContext:
    """Hold retrieval evidence and validated citation metadata for a chat turn."""

    intent: str
    prompt_context: str
    citations: list[dict[str, Any]]
    fallback: str | None = None


class RagService:
    """Resolve allowed policy documents and retrieve grounded help or policy evidence."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        embedding: EmbeddingService,
        policies: PolicyRepository,
        chunks: ChunkRepository,
        manuals: ManualDocumentRepository,
        statuses: VectorStatusRepository,
        settings: Settings,
        vision_provider: LLMProvider,
        vision_config: ModelConfig,
    ) -> None:
        """Store injected repositories, providers, and trusted runtime configuration."""
        self._session = session
        self._embedding = embedding
        self._policies = policies
        self._chunks = chunks
        self._manuals = manuals
        self._statuses = statuses
        self._settings = settings
        self._vision_provider = vision_provider
        self._vision_config = vision_config

    async def close(self) -> None:
        """Release the per-request embedding provider client."""
        await self._embedding.close()

    async def prepare_context(
        self,
        *,
        message: str,
        conversation: Conversation,
        user_id: str,
        intent_hint: str | None,
        policy_id: UUID | None,
        revision_id: UUID | None,
        revision_label: str | None,
    ) -> RagContext:
        """Resolve the turn intent, enforce source scope, and return grounded evidence."""
        has_policy_selector = any((policy_id, revision_id, revision_label))
        if intent_hint is not None:
            intent = intent_hint
        elif has_policy_selector or (
            conversation.policy_context and not _HELP_TERMS.search(message)
        ):
            intent = "personal"
        else:
            intent = self._classify_intent(message, policy_id)
        if intent == "personal":
            return await self._prepare_policy_context(
                message=message,
                conversation=conversation,
                user_id=user_id,
                policy_id=policy_id,
                revision_id=revision_id,
                revision_label=revision_label,
            )
        return await self._prepare_manual_context(message)

    @staticmethod
    def _classify_intent(message: str, policy_id: UUID | None) -> str:
        """Choose personal policy retrieval for policy-specific language and help otherwise."""
        if policy_id is not None or _PERSONAL_TERMS.search(message):
            return "personal"
        return "help"

    async def _prepare_policy_context(
        self,
        *,
        message: str,
        conversation: Conversation,
        user_id: str,
        policy_id: UUID | None,
        revision_id: UUID | None,
        revision_label: str | None,
    ) -> RagContext:
        """Authorize a policy selection, persist its revision, and retrieve declaration text."""
        try:
            user_uuid = UUID(user_id)
        except ValueError as exc:
            raise UnauthorizedError from exc
        identity = await self._policies.get_user_identity(user_uuid)
        if identity is None:
            raise UnauthorizedError

        code_match = _POLICY_CODE.search(message)
        context = conversation.policy_context or {}
        use_latest = bool(_LATEST_REQUEST.search(message))
        requested_policy_id = policy_id
        if requested_policy_id is None and code_match:
            requested_policy_id = None
        elif requested_policy_id is None and not use_latest:
            try:
                requested_policy_id = UUID(str(context.get("policy_id")))
            except (ValueError, TypeError):
                requested_policy_id = None

        policy = await self._policies.get_allowed_policy(
            user_id=user_uuid,
            user_type=identity.user_type,
            policy_id=requested_policy_id,
            policy_code=code_match.group(0) if code_match else None,
        )
        if policy is None:
            raise AppError("POLICY_NOT_FOUND", "No accessible policy was found", 404)

        selected_revision_id = revision_id
        selected_label = revision_label
        if selected_revision_id is None and selected_label is None and not use_latest:
            label_match = _REVISION_LABEL.search(message)
            selected_label = label_match.group(1) if label_match else None
            if selected_label is None and context.get("policy_id") == str(policy.id):
                try:
                    selected_revision_id = UUID(str(context.get("revision_id")))
                except (ValueError, TypeError):
                    selected_revision_id = None

        revision = await self._policies.get_revision(
            policy_id=policy.id,
            revision_id=selected_revision_id,
            revision_label=selected_label,
        )
        if revision is None:
            raise AppError(
                "POLICY_REVISION_NOT_FOUND",
                "No matching policy revision was found",
                404,
            )

        conversation.policy_context = {
            "policy_id": str(policy.id),
            "policy_code": policy.policy_code,
            "policy_holder_id": str(policy.policy_holder_id),
            "revision_id": str(revision.id),
            "revision_label": revision.revision_label,
        }
        await self._session.commit()

        document = await self._policies.get_visible_declaration(
            policy_id=policy.id,
            revision_id=revision.id,
        )
        if document is None or not document.file_path:
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback="I could not find a visible declaration for the selected revision.",
            )
        pdf_bytes = await self._download_document(document.file_path)
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()
        await self._ensure_policy_vectors(
            document_id=document.id,
            policy=policy,
            pdf_bytes=pdf_bytes,
            content_hash=content_hash,
        )
        query_vector = await self._embedding.embed_query(message)
        found = await self._chunks.search(
            embedding=query_vector,
            dimensions=self._embedding.dimensions,
            embedding_model_id=self._embedding.model_id,
            tenant_id=policy.policy_holder_id,
            policy_id=policy.id,
            source_id=document.id,
            query=message,
        )
        return self._format_context(
            "personal",
            found,
            policy=policy,
            revision_label=revision.revision_label,
        )

    async def _prepare_manual_context(self, message: str) -> RagContext:
        """Retrieve published manual chunks using a null tenant filter."""
        documents = await self._manuals.list_published()
        for document in documents:
            await self._ensure_manual_vectors(document)
        query_vector = await self._embedding.embed_query(message)
        chunks: list[RetrievedChunk] = []
        # Manuals use SQL NULL as their public tenant.
        chunks.extend(
            await self._chunks.search(
                embedding=query_vector,
                dimensions=self._embedding.dimensions,
                embedding_model_id=self._embedding.model_id,
                tenant_id=None,
                policy_id=None,
                query=message,
            )
        )
        return self._format_context("help", chunks)

    async def _download_document(self, file_path: str) -> bytes:
        """Download a policy document from the configured storage origin only."""
        if not self._settings.storage_base_url:
            raise ServiceConfigurationError
        base_url = self._settings.storage_base_url.rstrip("/") + "/"
        url = urljoin(base_url, quote(file_path.lstrip("/"), safe="/:%@"))
        if urlsplit(url).netloc != urlsplit(base_url).netloc:
            raise AppError("POLICY_DOCUMENT_UNAVAILABLE", "Policy document is unavailable", 502)
        try:
            async with httpx.AsyncClient(timeout=45.0, follow_redirects=False) as client:
                response = await client.get(url)
                response.raise_for_status()
                if len(response.content) > 50 * 1024 * 1024:
                    raise AppError(
                        "POLICY_DOCUMENT_TOO_LARGE",
                        "Policy document is too large to process",
                        413,
                    )
                if not response.content.startswith(b"%PDF-"):
                    raise AppError(
                        "INVALID_POLICY_DOCUMENT",
                        "Policy document is unavailable",
                        422,
                    )
                return response.content
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.error("policy_document_download_failed", error_type=type(exc).__name__)
            raise AppError(
                "POLICY_DOCUMENT_UNAVAILABLE",
                "Policy document is unavailable",
                502,
            ) from exc

    async def _ensure_policy_vectors(
        self,
        *,
        document_id: UUID,
        policy: PublicPolicy,
        pdf_bytes: bytes,
        content_hash: str,
    ) -> None:
        """Lazily parse, embed, and persist an authorized declaration for the active model."""
        status = await self._statuses.get(
            source_type="policy_document",
            source_id=document_id,
            embedding_model_id=self._embedding.model_id,
        )
        if status is not None and status.status == "ready" and status.content_hash == content_hash:
            return
        await self._statuses.set_status(
            source_type="policy_document",
            source_id=document_id,
            embedding_model_id=self._embedding.model_id,
            content_hash=content_hash,
            status="processing",
        )
        await self._session.commit()
        try:
            try:
                pages = pdf_pages(pdf_bytes, include_images=False)
            except ValueError as exc:
                raise AppError(
                    "INVALID_POLICY_DOCUMENT",
                    "Policy document could not be read",
                    422,
                ) from exc
            identity = await self._policies.get_user_identity(policy.policy_holder_id)
            names = identity.names if identity is not None else ()
            page_text = [(page_number, redact_pii(value, names)) for page_number, value, _ in pages]
            if not any(value for _, value in page_text):
                raise AppError(
                    "POLICY_DOCUMENT_EMPTY",
                    "Policy document contains no readable text",
                    422,
                )
            raw_chunks = chunks_from_pages(page_text)
            stored_chunks: list[tuple[str, int | None, str | None, dict[str, Any], int]] = [
                (value, page, section, {"policy_code": policy.policy_code}, count_tokens(value))
                for value, page, section in raw_chunks
            ]
            vectors = await self._embed_chunks(
                [row[0] for row in stored_chunks],
                title=policy.policy_code,
            )
            await self._chunks.replace_source(
                source_type="policy_document",
                source_id=document_id,
                embedding_model_id=self._embedding.model_id,
                tenant_id=policy.policy_holder_id,
                policy_id=policy.id,
                chunks=stored_chunks,
                vectors=vectors,
            )
            await self._statuses.set_status(
                source_type="policy_document",
                source_id=document_id,
                embedding_model_id=self._embedding.model_id,
                content_hash=content_hash,
                status="ready",
                chunk_count=len(stored_chunks),
            )
            await self._session.commit()
        except Exception as exc:
            await self._session.rollback()
            await self._statuses.set_status(
                source_type="policy_document",
                source_id=document_id,
                embedding_model_id=self._embedding.model_id,
                content_hash=content_hash,
                status="failed",
                error_message=type(exc).__name__,
            )
            await self._session.commit()
            raise

    async def _ensure_manual_vectors(self, document: ManualDocumentSummary) -> None:
        """Lazily chunk and embed one structured manual for the active model."""
        status = await self._statuses.get(
            source_type="manual_document",
            source_id=document.id,
            embedding_model_id=self._embedding.model_id,
        )
        if (
            status is not None
            and status.content_hash == document.content_hash
            and status.status in {"ready", "failed", "processing", "expired"}
        ):
            # A failed or interrupted ingestion can still have useful committed chunks.
            # Keep those searchable instead of re-embedding them during every chat turn.
            return

        source_document = None
        if status is not None and document.source_format == "pdf":
            source_document = await self._manuals.get_by_id(document.id)
            if source_document is not None:
                legacy_hash = hashlib.sha256(
                    json.dumps(
                        source_document.module_content,
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()
                if status.content_hash == legacy_hash and status.status in {
                    "ready",
                    "failed",
                    "processing",
                }:
                    # Older PDF ingestion stored the extracted-content hash. Migrate that
                    # status in place so this large JSON value is not loaded on later chats.
                    status.content_hash = document.content_hash
                    await self._session.commit()
                    return

        if source_document is None:
            source_document = await self._manuals.get_by_id(document.id)
        if source_document is None:
            return
        module_content = source_document.module_content
        pdf_pages_value = module_content.get("pages")
        if module_content.get("source_format") == "pdf" and isinstance(pdf_pages_value, list):
            pages = [
                (
                    int(page["page_number"]),
                    redact_pii(str(page.get("text") or ""), ()),
                )
                for page in pdf_pages_value
                if isinstance(page, dict) and isinstance(page.get("page_number"), int)
            ]
            raw_chunks = chunks_from_pages(pages)
        elif module_content.get("source_format") == "pdf":
            previous_model_id = await self._statuses.get_ready_model_id(
                source_type="manual_document",
                source_id=source_document.id,
                excluding_model_id=self._embedding.model_id,
            )
            if previous_model_id is None:
                return
            raw_chunks = [
                (
                    value,
                    page or 1,
                    section or "Document text",
                )
                for value, page, section, _, _ in await self._chunks.list_source_text(
                    source_type="manual_document",
                    source_id=source_document.id,
                    embedding_model_id=previous_model_id,
                )
            ]
        else:
            pages = [(1, redact_pii(_flatten_content(module_content), ()))]
            raw_chunks = chunks_from_pages(pages)
        if not raw_chunks:
            return
        stored_chunks: list[tuple[str, int | None, str | None, dict[str, Any], int]] = [
            (
                value,
                page,
                section,
                {"title": source_document.title, "flow_key": source_document.flow_key},
                count_tokens(value),
            )
            for value, page, section in raw_chunks
        ]
        await self._statuses.set_status(
            source_type="manual_document",
            source_id=document.id,
            embedding_model_id=self._embedding.model_id,
            content_hash=document.content_hash,
            status="processing",
        )
        await self._session.commit()
        try:
            vectors = await self._embed_chunks(
                [row[0] for row in stored_chunks],
                title=source_document.title,
            )
        except Exception as exc:
            await self._session.rollback()
            await self._statuses.set_status(
                source_type="manual_document",
                source_id=document.id,
                embedding_model_id=self._embedding.model_id,
                content_hash=document.content_hash,
                status="failed",
                error_message=type(exc).__name__,
            )
            await self._session.commit()
            raise
        await self._chunks.replace_source(
            source_type="manual_document",
            source_id=source_document.id,
            embedding_model_id=self._embedding.model_id,
            tenant_id=None,
            policy_id=None,
            chunks=stored_chunks,
            vectors=vectors,
        )
        await self._statuses.set_status(
            source_type="manual_document",
            source_id=source_document.id,
            embedding_model_id=self._embedding.model_id,
            content_hash=source_document.content_hash,
            status="ready",
            chunk_count=len(stored_chunks),
        )
        await self._session.commit()

    async def _embed_chunks(
        self,
        values: list[str],
        *,
        title: str | None = None,
    ) -> list[list[float]]:
        """Embed text in bounded batches through the selected model."""
        vectors: list[list[float]] = []
        for start in range(0, len(values), 32):
            vectors.extend(
                await self._embedding.embed_documents(
                    values[start : start + 32],
                    title=title,
                )
            )
        return vectors

    @staticmethod
    def _format_context(
        intent: str,
        chunks: list[RetrievedChunk],
        *,
        policy: PublicPolicy | None = None,
        revision_label: str | None = None,
    ) -> RagContext:
        """Format retrieved chunks with allowlisted citation identifiers."""
        if not chunks:
            return RagContext(
                intent=intent,
                prompt_context="",
                citations=[],
                fallback=(
                    "I could not find this detail in the available documents. "
                    "Please contact support."
                ),
            )
        citations: list[dict[str, Any]] = []
        blocks: list[str] = []
        for index, chunk in enumerate(chunks[:8], start=1):
            reference = f"C{index}"
            citation: dict[str, Any] = {
                "citation_id": reference,
                "source_type": chunk.source_type,
                "source_id": str(chunk.source_id),
                "chunk_id": str(chunk.chunk_id),
                "section_ref": chunk.section_ref,
                "page_number": chunk.page_number,
            }
            if policy is not None:
                citation["policy_code"] = policy.policy_code
                citation["revision_label"] = revision_label
            citations.append(citation)
            blocks.append(f"[{reference}] {chunk.chunk_text}")
        return RagContext(intent=intent, prompt_context="\n\n".join(blocks), citations=citations)


def _flatten_content(value: Any) -> str:
    """Convert nested manual JSON content into searchable text."""
    if isinstance(value, dict):
        return "\n".join(
            f"{key}: {_flatten_content(item)}" for key, item in value.items() if item is not None
        )
    if isinstance(value, list):
        return "\n".join(_flatten_content(item) for item in value)
    if isinstance(value, str | int | float | bool):
        return str(value)
    return ""
