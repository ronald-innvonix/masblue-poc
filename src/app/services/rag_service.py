"""Resolve trusted document context and retrieve tenant-scoped RAG evidence."""

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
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
from app.repositories.policy_repo import SUPER_ADMIN, PolicyMetadata, PolicyRepository
from app.repositories.vector_status_repo import VectorStatusRepository
from app.services.embedding_service import EmbeddingService
from app.utils.document_text import (
    chunks_from_pages,
    count_tokens,
    pdf_extraction_hash,
    pdf_pages,
    redact_pii,
)

logger = structlog.get_logger(__name__)
_PERSONAL_TERMS = re.compile(
    r"\b(my policy|my coverage|my deductible|my declaration|my premium|policy number|"
    r"policy|premium|coverage|deductible|endorsement|declaration|revision|claim|insured)\b",
    re.IGNORECASE,
)
_HELP_TERMS = re.compile(
    r"\b(help|how do i|manual|screen|dashboard|navigate|flow|menu|button|page|"
    r"step|steps|where|click|open|upload|submit|download|login|log in|sign up|signup|"
    r"account|system|app|application|assistant|agent)\b",
    re.IGNORECASE,
)
_POLICY_CODE = re.compile(r"\bP-[A-Z0-9]+(?:-[A-Z0-9]+){1,4}\b", re.IGNORECASE)
_REVISION_LABEL = re.compile(
    r"\b(?:policy\s+)?(?:revision|rev(?:ision)?|version)\s*[:#-]?\s*(R?\d+)\b",
    re.IGNORECASE,
)
_POLICYHOLDER_NAME = re.compile(
    r"(?:\bfor\s+|\bof\s+(?!\w+\s+for\b)|"
    r"^(?=[A-Z][\w-]*\s+[A-Z][\w-]*(?:['’]s)?"
    r"(?:\s+(?:amended|updated|revised|renewal|declaration|document|pdf)){0,4}\s+policy\b))"
    r"(?!this\b|that\b|my\b|your\b|our\b|their\b|the\b|any\b)"
    r"([A-Z][\w-]*(?:\s+[A-Z][\w-]*){1,3}?)"
    r"(?:['’]s)?(?:\s+(?:amended|updated|revised|renewal|declaration|document|pdf))"
    r"{0,4}(?:\s+policy\b|[.!?,]?\s*$)",
    re.IGNORECASE,
)
_LATEST_REQUEST = re.compile(
    r"\b(latest|newest|most recent)\b",
    re.IGNORECASE,
)
_POLICY_METADATA_FIELDS = {
    "policy_id": re.compile(r"\bpolicy\s+(?:id|number|no\.?|code)\b", re.IGNORECASE),
    "effective_dates": re.compile(
        r"\b(?:effective|policy period|expiration|expiry|start|end)\s+dates?\b|"
        r"\b(?:effective|expiration|expiry)\s+date\b",
        re.IGNORECASE,
    ),
    "revision": re.compile(r"\b(?:revision|rev(?:ision)?|version)\b", re.IGNORECASE),
    "current_state": re.compile(r"\b(?:current\s+)?(?:state|status)\b", re.IGNORECASE),
    "total_property_premium": re.compile(
        r"\b(?:total\s+property\s+premium|property\s+premium|total\s+premium)\b",
        re.IGNORECASE,
    ),
}
_METADATA_QUERY_FILLER = re.compile(
    r"\b(?:give|me|only|also|please|show|tell|provide|share|what|is|are|the|a|an|"
    r"with|for|of|and|or|to|this|that|my|your|current|policy|declaration|amended|"
    r"details|information|about)\b",
    re.IGNORECASE,
)
_GREETING_QUERY = re.compile(
    r"^\s*(hi|hello|hey|good morning|good afternoon|good evening|how are you(?: doing)?|"
    r"how is it going|how's it going|thanks|thank you|bye|goodbye)\s*[!.?,]*\s*$",
    re.IGNORECASE,
)
_CAPABILITY_QUERY = re.compile(
    r"\b(what can (you|the assistant|the agent) (help me with|help with|do)|"
    r"what are your capabilities|what are you capable of|what do you do|"
    r"what is your role|who are you|what is this (system|app|assistant))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RagContext:
    """Hold retrieval evidence and validated citation metadata for a chat turn."""

    intent: str
    prompt_context: str
    citations: list[dict[str, Any]]
    fallback: str | None = None
    scope_notice: str | None = None
    redact_values: tuple[str, ...] = ()
    conversational: bool = False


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

    def _capability_summary(self) -> str:
        """Describe the role-scoped sources available to the assistant."""
        return (
            "I can help with system flows using the available guides and look up policy "
            "documents that your account is authorized to access."
        )

    def _out_of_scope_reply(self, intent: str = "help") -> str:
        """Ask for the next useful clue when scoped retrieval has no supporting evidence."""
        if intent == "personal":
            return (
                "I couldn’t find that detail in the policy information I can access. Could you "
                "share the policyholder’s name, policy ID, or another reference? I can also "
                "help with a system flow."
            )
        return (
            "I couldn’t find that in the available help guides yet. Could you share the screen, "
            "step, or action you mean? I can also look up a policy you’re authorized to access."
        )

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
        greeting = _GREETING_QUERY.fullmatch(message)
        if greeting:
            # Let the chat model answer conversationally; its prompt supplies only the
            # assistant's actual scope and provider setup, never policy excerpts.
            return RagContext(
                intent="help",
                prompt_context="",
                citations=[],
                scope_notice=self._capability_summary(),
                conversational=True,
            )

        has_policy_selector = any((policy_id, revision_id, revision_label))
        has_personal_intent = (
            has_policy_selector
            or bool(_PERSONAL_TERMS.search(message))
            or bool(_POLICY_CODE.search(message))
            or bool(_POLICYHOLDER_NAME.search(message))
            or bool(_requested_metadata_fields(message))
        )
        has_help_intent = bool(_HELP_TERMS.search(message))

        if not has_personal_intent and (
            _CAPABILITY_QUERY.search(message)
            or (not has_help_intent and intent_hint in {"conversational", "other"})
        ):
            return RagContext(
                intent="help",
                prompt_context="",
                citations=[],
                scope_notice=self._capability_summary(),
                conversational=True,
            )

        # Classification routes retrieval; policy language and selectors still force the
        # authorized policy path, so a classifier result cannot bypass policy checks.
        if intent_hint == "both" or (has_personal_intent and has_help_intent):
            return await self._prepare_mixed_context(
                message=message,
                conversation=conversation,
                user_id=user_id,
                policy_id=policy_id,
                revision_id=revision_id,
                revision_label=revision_label,
            )
        if (
            has_personal_intent
            or (conversation.policy_context and not has_help_intent)
            or (intent_hint == "personal" and not has_help_intent)
        ):
            return await self._prepare_policy_context(
                message=message,
                conversation=conversation,
                user_id=user_id,
                policy_id=policy_id,
                revision_id=revision_id,
                revision_label=revision_label,
            )
        return await self._prepare_manual_context(message)

    async def _prepare_mixed_context(
        self,
        *,
        message: str,
        conversation: Conversation,
        user_id: str,
        policy_id: UUID | None,
        revision_id: UUID | None,
        revision_label: str | None,
    ) -> RagContext:
        """Retrieve both allowed sources and retain evidence only from each trusted scope."""
        private_names: tuple[str, ...] = ()
        try:
            requester_id = UUID(user_id)
        except ValueError:
            requester_id = None
        if requester_id is not None:
            identity = await self._policies.get_user_identity(requester_id)
            if identity is not None:
                private_names = identity.names
        notices: list[str] = []
        redact_values: tuple[str, ...] = private_names
        try:
            help_context = await self._prepare_manual_context(message, private_names)
        except AppError:
            help_context = RagContext("help", "", [])
            notices.append("I could not retrieve the help guides for that part.")
        try:
            policy_context = await self._prepare_policy_context(
                message=message,
                conversation=conversation,
                user_id=user_id,
                policy_id=policy_id,
                revision_id=revision_id,
                revision_label=revision_label,
            )
            redact_values = tuple(dict.fromkeys((*private_names, *policy_context.redact_values)))
        except UnauthorizedError:
            raise
        except AppError as exc:
            policy_context = RagContext("personal", "", [])
            if exc.code in {"POLICY_NOT_FOUND", "POLICY_REVISION_NOT_FOUND"}:
                notices.append("I could not access matching policy details for that part.")
            else:
                notices.append("I could not retrieve policy details for that part.")
        if (
            not policy_context.prompt_context
            and policy_context.fallback
            and any(
                item.get("source_type") == "policy_database"
                for item in policy_context.citations
            )
        ):
            policy_context = RagContext(
                intent="personal",
                prompt_context=f"[C1] {policy_context.fallback}",
                citations=policy_context.citations,
                scope_notice=policy_context.scope_notice,
                redact_values=policy_context.redact_values,
            )

        help_has_evidence = bool(help_context.citations)
        policy_has_evidence = bool(policy_context.citations)
        if not help_has_evidence and not any(
            "retrieve the help guides" in item for item in notices
        ):
            notices.append("I could not find that flow detail in the available help guides.")
        if not policy_has_evidence and (
            not any(
                "access matching policy" in item
                or "retrieve policy details" in item
                or "cannot process policy details" in item
                for item in notices
            )
        ):
            notices.append(
                "I could not find supporting details in your accessible policy documents."
            )
        policy_notice = " ".join(notices) or None

        if not help_has_evidence and not policy_has_evidence:
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=(
                    "I couldn’t find enough detail in the available guides or policy records. "
                    "Could you share which system flow you mean, or a policyholder name or "
                    "policy ID so I can check?"
                ),
                scope_notice=policy_notice,
                redact_values=redact_values,
            )

        contexts: list[str] = []
        citations: list[dict[str, Any]] = []
        for label, context in (
            ("HELP MANUAL", help_context),
            ("AUTHORIZED PERSONAL POLICY DOCUMENT", policy_context),
        ):
            if not context.prompt_context:
                continue
            offset = len(citations)

            def shift_citation(
                match: re.Match[str],
                citation_offset: int = offset,
            ) -> str:
                return f"[C{int(match.group(1)) + citation_offset}]"

            relabeled = re.sub(
                r"\[C(\d+)\]",
                shift_citation,
                context.prompt_context,
            )
            contexts.append(f"{label} EXCERPTS:\n{relabeled}")
            for citation in context.citations:
                item = dict(citation)
                item["citation_id"] = f"C{len(citations) + 1}"
                citations.append(item)
        return RagContext(
            intent="personal",
            prompt_context="\n\n".join(contexts),
            citations=citations,
            scope_notice=policy_notice,
            redact_values=redact_values,
        )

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
        holder_match = _POLICYHOLDER_NAME.search(message)
        context = conversation.policy_context or {}
        use_latest = bool(_LATEST_REQUEST.search(message))
        requested_policy_id = policy_id
        if requested_policy_id is None and not code_match and not holder_match and not use_latest:
            try:
                requested_policy_id = UUID(str(context.get("policy_id")))
            except (ValueError, TypeError):
                requested_policy_id = None

        if (
            identity.user_type == SUPER_ADMIN
            and requested_policy_id is None
            and not code_match
            and not holder_match
            and not use_latest
        ):
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=(
                    "Which policy would you like me to check? A policyholder’s name, policy ID, "
                    "or another reference will help me find the right record."
                ),
            )

        policy_code = code_match.group(0) if code_match else None
        if holder_match:
            matching_holders = await self._policies.find_policyholders_by_name(
                holder_match.group(1)
            )
            matching_policies = []
            for holder in matching_holders:
                matched_policy = await self._policies.get_allowed_policy(
                    user_id=user_uuid,
                    user_type=identity.user_type,
                    policy_id=requested_policy_id,
                    policy_code=policy_code,
                    policy_holder_id=holder.id,
                )
                if matched_policy is not None:
                    matching_policies.append(matched_policy)
            if len(matching_policies) > 1:
                return RagContext(
                    intent="personal",
                    prompt_context="",
                    citations=[],
                    fallback=(
                        "I found multiple policyholders with that name. Please include the "
                        "policy code so I can select the right policy."
                    ),
                )
            policy = matching_policies[0] if matching_policies else None
        else:
            policy = await self._policies.get_allowed_policy(
                user_id=user_uuid,
                user_type=identity.user_type,
                policy_id=requested_policy_id,
                policy_code=policy_code,
            )
        if policy is None:
            # An explicit new selector that fails must not leave an earlier policy
            # selected for a later underspecified follow-up in the same conversation.
            if policy_id is not None or code_match is not None or holder_match is not None:
                conversation.policy_context = {}
                await self._session.commit()
            if holder_match:
                clarification = (
                    f"I couldn’t find a policy I can access for {holder_match.group(1)}. Could "
                    "you share the policy ID or another reference?"
                )
            else:
                clarification = (
                    "I couldn’t find a policy I can access from those details. Could you share "
                    "the policy ID or the policyholder’s full name?"
                )
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=clarification,
            )

        policyholder_identity = await self._policies.get_user_identity(policy.policy_holder_id)
        redact_names = tuple(
            dict.fromkeys(
                (
                    *identity.names,
                    *(policyholder_identity.names if policyholder_identity is not None else ()),
                )
            )
        )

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

        metadata_fields = _requested_metadata_fields(message)
        if metadata_fields:
            metadata = await self._policies.get_policy_metadata(
                policy_id=policy.id,
                revision_id=revision.id,
            )
            metadata_answer = _format_policy_metadata(metadata, metadata_fields)
            if metadata_answer is not None and metadata is not None:
                return RagContext(
                    intent="personal",
                    prompt_context="",
                    citations=[
                        {
                            "citation_id": "DB1",
                            "source_type": "policy_database",
                            "source_id": str(metadata.policy_id),
                            "policy_id": str(metadata.policy_id),
                            "policy_code": metadata.policy_code,
                            "revision_id": str(metadata.revision_id),
                            "revision_label": metadata.revision_label,
                            "fields": list(metadata_fields),
                        }
                    ],
                    fallback=metadata_answer,
                    redact_values=(*redact_names, policy.policy_code),
                )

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
                redact_values=(*redact_names, policy.policy_code),
            )
        pdf_bytes = await self._download_document(document.file_path)
        content_hash = pdf_extraction_hash(pdf_bytes)
        await self._ensure_policy_vectors(
            document_id=document.id,
            policy=policy,
            pdf_bytes=pdf_bytes,
            content_hash=content_hash,
        )
        query_vector = await self._embedding.embed_query(
            _redact_retrieval_query(message, redact_names, policy.policy_code)
        )
        found = await self._chunks.search(
            embedding=query_vector,
            dimensions=self._embedding.dimensions,
            embedding_model_id=self._embedding.model_id,
            tenant_id=policy.policy_holder_id,
            policy_id=policy.id,
            source_id=document.id,
            query=message,
            distance_metric=self._embedding.distance_metric,
        )
        rag_context = self._format_context(
            "personal",
            found,
            policy=policy,
            revision_id=revision.id,
            revision_label=revision.revision_label,
            redact_values=(*redact_names, policy.policy_code),
        )
        return self._include_policy_identity(
            rag_context,
            policy=policy,
            revision_id=revision.id,
            revision_label=revision.revision_label,
            policyholder_name=(policyholder_identity.names[0] if policyholder_identity else None),
        )

    @staticmethod
    def _include_policy_identity(
        context: RagContext,
        *,
        policy: PublicPolicy,
        revision_id: UUID,
        revision_label: str | None,
        policyholder_name: str | None,
    ) -> RagContext:
        """Pair retrieved declaration excerpts with the authorized DB selection facts."""
        if not context.citations or not context.prompt_context:
            return context

        facts = [f"Policy ID: {policy.policy_code}"]
        if policyholder_name:
            facts.insert(0, f"Policyholder: {policyholder_name}")
        if revision_label:
            facts.append(f"Revision: {revision_label}")

        def shift_citation(match: re.Match[str]) -> str:
            return f"[C{int(match.group(1)) + 1}]"

        policy_citation = {
            "citation_id": "C1",
            "source_type": "policy_database",
            "source_id": str(policy.id),
            "policy_id": str(policy.id),
            "policy_code": policy.policy_code,
            "revision_id": str(revision_id),
            "revision_label": revision_label,
            "fields": ["policyholder", "policy_id", "revision"],
        }
        return RagContext(
            intent=context.intent,
            prompt_context=(
                "[C1] AUTHORIZED POLICY RECORD:\n"
                + "\n".join(facts)
                + "\n\n"
                + re.sub(r"\[C(\d+)\]", shift_citation, context.prompt_context)
            ),
            citations=[policy_citation, *context.citations],
            fallback=context.fallback,
            scope_notice=context.scope_notice,
            redact_values=context.redact_values,
            conversational=context.conversational,
        )

    async def _prepare_manual_context(
        self,
        message: str,
        redact_values: tuple[str, ...] = (),
    ) -> RagContext:
        """Retrieve published manual chunks using a null tenant filter."""
        documents = await self._manuals.list_published()
        for document in documents:
            await self._ensure_manual_vectors(document)
        query_vector = await self._embedding.embed_query(
            _redact_retrieval_query(message, redact_values)
        )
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
                distance_metric=self._embedding.distance_metric,
            )
        )
        return self._format_context("help", chunks, redact_values=redact_values)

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
                title="Policy declaration",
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

    def _format_context(
        self,
        intent: str,
        chunks: list[RetrievedChunk],
        *,
        policy: PublicPolicy | None = None,
        revision_id: UUID | None = None,
        revision_label: str | None = None,
        redact_values: tuple[str, ...] = (),
    ) -> RagContext:
        """Format retrieved chunks with allowlisted citation identifiers."""
        supported_chunks = [
            chunk
            for chunk in chunks
            if chunk.keyword_match
            or (
                chunk.semantic_similarity is not None
                and chunk.semantic_similarity >= self._settings.rag_min_similarity
            )
        ][:8]
        if not supported_chunks:
            return RagContext(
                intent=intent,
                prompt_context="",
                citations=[],
                fallback=self._out_of_scope_reply(intent),
                redact_values=redact_values,
            )
        citations: list[dict[str, Any]] = []
        blocks: list[str] = []
        for index, chunk in enumerate(supported_chunks, start=1):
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
                citation["policy_id"] = str(policy.id)
                citation["revision_id"] = str(revision_id) if revision_id else None
                citation["revision_label"] = revision_label
            citations.append(citation)
            blocks.append(f"[{reference}] {chunk.chunk_text}")
        return RagContext(
            intent=intent,
            prompt_context="\n\n".join(blocks),
            citations=citations,
            redact_values=redact_values,
        )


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


def _requested_metadata_fields(message: str) -> tuple[str, ...]:
    """Recognize concise policy-record questions without routing them to the LLM."""
    fields = tuple(
        field for field, pattern in _POLICY_METADATA_FIELDS.items() if pattern.search(message)
    )
    if not fields:
        return ()

    remainder = message
    for pattern in _POLICY_METADATA_FIELDS.values():
        remainder = pattern.sub(" ", remainder)
    for pattern in (_POLICYHOLDER_NAME, _POLICY_CODE, _REVISION_LABEL):
        remainder = pattern.sub(" ", remainder)
    remainder = _METADATA_QUERY_FILLER.sub(" ", remainder)
    remainder = re.sub(r"[^a-z0-9]+", " ", remainder, flags=re.IGNORECASE).strip()
    return fields if not remainder else ()


def _format_policy_metadata(
    metadata: PolicyMetadata | None,
    fields: tuple[str, ...],
) -> str | None:
    """Format requested record fields only when the read-only DB has every value."""
    if metadata is None:
        return None

    def format_date(value: datetime | None) -> str | None:
        if value is None or not hasattr(value, "strftime"):
            return None
        return value.strftime("%m/%d/%Y")

    current_state = metadata.current_state or metadata.status
    values: dict[str, str | None] = {
        "policy_id": metadata.policy_code,
        "effective_dates": (
            f"{format_date(metadata.effective_date)} – {format_date(metadata.expiration_date)}"
            if metadata.effective_date is not None and metadata.expiration_date is not None
            else None
        ),
        "revision": metadata.revision_label,
        "current_state": current_state.replace("_", " ").title() if current_state else None,
        "total_property_premium": (
            f"${metadata.total_premium:,.2f}" if metadata.total_premium is not None else None
        ),
    }
    if any(values.get(field) is None for field in fields):
        return None

    labels = {
        "policy_id": "Policy ID",
        "effective_dates": "Effective dates",
        "revision": "Revision",
        "current_state": "Current state",
        "total_property_premium": "Total Property Premium",
    }
    return "\n".join(f"{labels[field]}: {values[field]}" for field in fields)


def _redact_retrieval_query(
    value: str,
    names: tuple[str, ...] = (),
    policy_code: str | None = None,
) -> str:
    """Remove direct identifiers before sending a query to an embedding provider."""
    value = redact_pii(value, names)
    value = _POLICY_CODE.sub("[REDACTED POLICY NUMBER]", value)
    value = re.sub(
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
        "[REDACTED ID]",
        value,
        flags=re.IGNORECASE,
    )
    if policy_code:
        value = re.sub(
            re.escape(policy_code),
            "[REDACTED POLICY NUMBER]",
            value,
            flags=re.IGNORECASE,
        )
    return value
