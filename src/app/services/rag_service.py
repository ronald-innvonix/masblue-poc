"""Resolve trusted document context and retrieve tenant-scoped RAG evidence."""

import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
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
from app.models.message import Message
from app.models.public_policy import PublicPolicy
from app.repositories.chunk_repo import ChunkRepository, RetrievedChunk
from app.repositories.manual_document_repo import ManualDocumentRepository, ManualDocumentSummary
from app.repositories.policy_repo import (
    AGENCY_USER,
    MANAGEMENT_STAFF,
    POLICY_HOLDER,
    SUPER_ADMIN,
    PolicyMetadata,
    PolicyRepository,
)
from app.repositories.product_quote_repo import PolicyTypeDetails, ProductQuoteRepository
from app.repositories.vector_status_repo import VectorStatusRepository
from app.services.embedding_service import EmbeddingService
from app.utils.document_text import (
    chunks_from_pages,
    count_tokens,
    pdf_extraction_hash,
    pdf_pages,
    redact_pii,
    structured_manual_chunks,
)

logger = structlog.get_logger(__name__)
_PERSONAL_TERMS = re.compile(
    r"\b(my policy|my coverage|my deductible|my declaration|my premium|policy number|"
    r"polic(?:y|ies|e?s)|premium|coverage|deductible|endorsement|declaration|revision|claim|insured|"
    r"quotation|quote|questionnaire|payment method|additional insured|liabilit(?:y|ies))\b",
    re.IGNORECASE,
)
_PERSONAL_RECORD_QUERY = re.compile(
    r"\b(?:what|which|show|list|tell\s+me|give\s+me|how\s+many)\b.{0,80}"
    r"\b(?:i|my|we|our)\b.{0,40}\b(?:buy|bought|purchase|purchased|own|owned|"
    r"hold|held|insure|insured|paid\s+for)\b",
    re.IGNORECASE,
)
_PERSON_PRONOUN = re.compile(r"\b(?:he|she|they|him|her|them|his|hers|their|theirs)\b", re.I)
_HELP_TERMS = re.compile(
    r"\b(help|how do i|manual|screen|dashboard|navigate|flow|menu|button|page|"
    r"step|steps|where|click|open|upload|submit|download|login|log in|sign up|signup|"
    r"account|system|app|application|assistant|agent|portal|integrations?|modules?|guides?)\b",
    re.IGNORECASE,
)
_POLICY_CODE = re.compile(r"\bP-[A-Z0-9]+(?:-[A-Z0-9]+){1,4}\b", re.IGNORECASE)
_AGENT_COMMISSION_QUERY = re.compile(r"\bcommissions?\b", re.I)
_AGENT_NAME_PATTERNS = (
    re.compile(
        r"\b(?:agent|producer)\s+(?:named\s+)?"
        r"([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){1,3}?)"
        r"(?=['’]s\b|\s+(?:commission|policy|policies|on|for|of|earned|made|in|during)\b|[,.?!]|$)",
        re.I,
    ),
    re.compile(
        r"\b([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){1,3})['’]s\s+"
        r"(?:(?:agent|producer)\s+)?commissions?\b",
        re.I,
    ),
    re.compile(
        r"\bcommissions?\s+(?:for|of)\s+"
        r"([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){1,3}?)"
        r"(?=['’]s\b|\s+(?:policy|policies|in|during|earned|made)\b|[,.?!]|$)",
        re.I,
    ),
)
_REVISION_LABEL = re.compile(
    r"\b(?:policy\s+)?(?:revision|rev(?:ision)?|version)\s*[:#-]?\s*(R?\d+)\b|"
    r"\b(R\d+)\b",
    re.IGNORECASE,
)
_POLICYHOLDER_NAME = re.compile(
    r"(?:\bfor\s+|\bof\s+(?!\w+\s+for\b)|"
    r"^(?=[A-Z][\w-]*\s+[A-Z][\w-]*(?:['’]s)?"
    r"(?:\s+(?:amended|updated|revised|renewal|declaration|document|pdf)){0,4}\s+policy\b))"
    r"(?!this\b|that\b|my\b|your\b|our\b|their\b|the\b|any\b|it\b|same\b|"
    r"which\b|what\b|who\b|where\b|when\b|why\b|above\b|previous\b|prior\b|"
    r"selected\b|current\b|revision\b|version\b|quote\b|quotation\b|"
    r"review\b|check\b|summari[sz]e\b|find\b|list\b|"
    r"give\b|tell\b|show\b|provide\b|share\b|send\b|policy\b|details\b)"
    r"([A-Z][\w-]*(?:\s+[A-Z][\w-]*){1,3}?)"
    r"(?:['’]s)?(?:\s+(?:amended|updated|revised|renewal|declaration|document|pdf))"
    r"{0,4}(?:\s+policy\b|[.!?,]?\s*$)",
    re.IGNORECASE,
)
_POSSESSIVE_POLICYHOLDER_NAME = re.compile(
    r"\b([A-Z][\w-]*(?:\s+[A-Z][\w-]*){1,3})['’]s\s+"
    r"(?:(?:current|active|first|latest|newest|most recent|policy|policies|"
    r"quotation|quote|questionnaire|declaration|in|for|during|of|year)\b|20\d{2}\b|"
    r"claims?\b|\s){0,10}.*\b(?:policy|policies|quotation|quote|questionnaire|"
    r"declaration|document|claims?)\b",
    re.IGNORECASE,
)
_POLICY_YEAR = re.compile(r"\b(20\d{2})\b")
_ACTIVE_POLICY_REQUEST = re.compile(
    r"\b(?:active|in[- ]force|currently in force|current\s+(?:active\s+)?"
    r"polic(?:y|ies)\b(?!\s+(?:status|state|id|code|number|revision)))\b",
    re.I,
)
_SELECTION_CHOICE = re.compile(r"^\s*(?:(?:option|number|no\.?|#)\s*)?(\d{1,2})\s*[.!)]?\s*$", re.I)
_ORDINAL_POLICY = re.compile(r"\b(first|second|third|fourth|fifth)\b", re.I)
_ORDINAL_CHOICE = re.compile(
    r"^\s*(?:the\s+)?(first|second|third|fourth|fifth)"
    r"(?:\s+(?:one|option|policy|document|holder))?\s*[.!)]?\s*$",
    re.I,
)
_DOCUMENT_KINDS = {
    "quotation": re.compile(r"\b(quotation|quote)\b", re.I),
    "questionnaire": re.compile(r"\b(questionnaire|application form)\b", re.I),
    "declaration": re.compile(r"\b(declaration)\b", re.I),
}
_LATEST_REQUEST = re.compile(
    r"\b(latest|newest|most recent)\b",
    re.IGNORECASE,
)
_POLICY_METADATA_FIELDS = {
    "policy_id": re.compile(
        r"\bpolicy\s+(?:id|number|no\.?|code)\b|\btype\s*,?\s*id\b",
        re.IGNORECASE,
    ),
    "quote_id": re.compile(r"\bquote\s+(?:id|number|no\.?|code)\b", re.IGNORECASE),
    "effective_dates": re.compile(
        r"\b(?:effective|policy period|coverage period|term|expiration|expiry|start|end)"
        r"\s+dates?\b|"
        r"\b(?:effective|expiration|expiry)\s+date\b",
        re.IGNORECASE,
    ),
    "revision": re.compile(r"\b(?:revision|rev(?:ision)?|version)\b", re.IGNORECASE),
    "policy_status": re.compile(
        r"\bpolicy\s+status\b|\bstatus\s+of\s+(?:(?:this|the|his|her|their)\s+)?policy\b|"
        r"\bwhat(?:'s|\s+is)\s+(?:the\s+)?status\b",
        re.IGNORECASE,
    ),
    "current_state": re.compile(
        r"\b(?:policy\s+)?(?:lifecycle|current\s+state)\b",
        re.IGNORECASE,
    ),
    "total_property_premium": re.compile(
        r"\b(?:total\s+property\s+premium|property\s+premium|total\s+premium)\b",
        re.IGNORECASE,
    ),
}
_POLICY_TYPE_QUERY = re.compile(r"\bpolicy\s+type\b", re.IGNORECASE)
_POLICYHOLDER_TYPES_QUERY = re.compile(
    r"\b(?:which|what)\s+(?:policy\s+)?types?\b.*\b(?:purchased|bought|own|has|have)\b|"
    r"\bpolicy\s+types?\b.*\b(?:purchased|bought)\b",
    re.IGNORECASE,
)
_POLICYHOLDER_POLICY_LIST_QUERY = re.compile(
    r"\b(?:list|show|give\s+me|what\s+are)\b.{0,40}\bpolic(?:y|ies|e?s)\b.{0,50}"
    r"\b(?:purchased|bought|owned)\b|"
    r"\bpolic(?:y|ies|e?s)\b.{0,30}\b(?:purchased|bought|owned)\b",
    re.IGNORECASE,
)
_POLICY_COUNT_QUERY = re.compile(
    r"\bhow\s+many\b.{0,30}\bpolicies\b|\b(?:count|number)\s+of\s+policies\b",
    re.IGNORECASE,
)
_CLAIM_COUNT_QUERY = re.compile(
    r"\bhow\s+many\b.{0,30}\bclaims?\b|"
    r"\b(?:count|number)\s+of\s+claims?\b",
    re.IGNORECASE,
)
_CLAIM_STATUS_QUERY = re.compile(
    r"\bclaim\s+status\b|"
    r"\bstatus\s+of\s+(?:(?:the|recent|latest|newest)\s+)?claims?\b|"
    r"\b(?:open|working|in\s+progress|paid|approved|under\s+review|review|closed|"
    r"archived?|partial(?:ly)?\s+(?:paid|payment))\s+claims?\b|"
    r"\bclaims?\b.{0,25}\b(?:open|working|in\s+progress|paid|approved|review|closed|"
    r"archived?|partial(?:ly)?\s+(?:paid|payment))\b",
    re.IGNORECASE,
)
_RECENT_CLAIMS_QUERY = re.compile(
    r"\b(?:recent|latest|most\s+recent|newest)\s+claims?\b|"
    r"\b(?:recent|latest|most\s+recent|newest)\s+claim\s+activity\b",
    re.IGNORECASE,
)
_RECENT_POLICY_ACTIVITY_QUERY = re.compile(
    r"\b(?:last|latest|most\s+recent(?:ly)?|newest)\s+"
    r"(?:(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+)?"
    r"(?:(?:purchased|bought|owned|issued|recorded)\s+)?polic(?:y|ies)\b|"
    r"\b(?:last|latest|most\s+recent(?:ly)?|newest)\s+"
    r"(?:(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+)?"
    r"polic(?:y|ies)\b.{0,30}\b(?:purchased|bought|owned|issued)\b|"
    r"\b(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:most\s+recent(?:ly)?|latest|newest)\s+"
    r"(?:(?:purchased|bought|owned|issued)\s+)?polic(?:y|ies)\b|"
    r"\b(?:purchased|bought|owned)\s+polic(?:y|ies)\b|"
    r"\b(?:recent|latest|most\s+recent|newest)\s+policy\s+"
    r"(?:activity|records?|updates?)\b|"
    r"\b(?:review|show|list|check|summari[sz]e)\s+(?:the\s+)?"
    r"(?:recent|latest|most\s+recent|newest)\s+polic(?:y|ies)\b",
    re.IGNORECASE,
)
_POLICY_RESULT_COUNT = re.compile(
    r"\b(?:last|latest|newest|most\s+recent(?:ly)?)\s+"
    r"(?P<count>\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\b|"
    r"\b(?P<count_before>\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:most\s+recent|latest|newest)\b",
    re.IGNORECASE,
)
_POLICY_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_POLICYHOLDER_CLAIMS_QUERY = re.compile(
    r"\b(?:any|made|filed|have|has)\b.{0,50}\bclaims?\b|\bclaims?\b.{0,50}\b"
    r"(?:any|made|filed|under\s+(?:any|all)\s+(?:his|her|their|the user's?)\s+polic)",
    re.IGNORECASE,
)
_POLICY_INSIGHT_QUERY = re.compile(
    r"\b(policy\s+types?|optional\s+coverages?|optional\s+liabilit(?:y|ies)|"
    r"claims?|payment\s+method|payment\s+mode|additional\s+insureds?)\b",
    re.IGNORECASE,
)
_POLICYHOLDER_SUBJECT = re.compile(
    r"\b(?:does|did|has|have)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){1,3}?)"
    r"\s+(?=(?:have|has|buy|bought|purchase|purchased|make|made|file|filed|"
    r"select|selected|use|uses|used)\b)|"
    r"^\s*(?!which\b|what\b|who\b|where\b|when\b|why\b|give\b|show\b|list\b)"
    r"([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+){1,3})\s+"
    r"(?=(?:has|have|bought|purchased|selected|made|filed)\b)",
    re.IGNORECASE,
)
_POLICY_STATUS_PATTERNS = (
    ("PENDING_PAYMENT", re.compile(r"\bpending[\s_-]+payment\b", re.I)),
    ("CANCELLED", re.compile(r"\bcancelled\b|\bcanceled\b", re.I)),
    ("SUSPENDED", re.compile(r"\bsuspended\b", re.I)),
    ("EXPIRED", re.compile(r"\bexpired\b|\bexpiration\b", re.I)),
    ("ARCHIVE", re.compile(r"\barchived?\b", re.I)),
    ("ACTIVE", re.compile(r"\bactive\b|\bin[\s-]+force\b|\binforce\b", re.I)),
)
_CLAIM_STATUS_PATTERNS = (
    ("partial_payment", re.compile(r"\bpartial(?:ly)?[\s_-]+(?:paid|payment)\b", re.I)),
    ("working", re.compile(r"\bworking\b|\bin[\s-]+progress\b", re.I)),
    ("approved", re.compile(r"\bapproved\b", re.I)),
    ("review", re.compile(r"\b(?:under\s+)?review\b", re.I)),
    ("closed", re.compile(r"\bclosed\b", re.I)),
    ("paid", re.compile(r"\bpaid\b", re.I)),
    ("open", re.compile(r"\bopen\b", re.I)),
    ("archive", re.compile(r"\barchived?\b", re.I)),
)
_PRODUCT_CATALOG_QUERY = re.compile(
    r"\b(policy\s+types?|product\s+types?|coverage\s+options?|insurance\s+products?)\b",
    re.IGNORECASE,
)
_PRODUCT_FORM_QUERY = re.compile(
    r"\b(forms?|templates?|questionnaires?|application forms?|"
    r"questions? on (?:the )?(?:form|application)|form questions?)\b|"
    r"\bquestions?\b.{0,35}\b(?:in|on|used|asked|for)\b.{0,20}"
    r"\b(?:form|template|questionnaire|application)\b",
    re.IGNORECASE,
)
_NEW_QUOTE_INQUIRY = re.compile(
    r"\b(get|create|start|request|prepare|need|want|possible|new)\b.{0,60}"
    r"\b(quote|quotation)s?\b|\b(quote|quotation)s?\b.{0,50}\b(for|new|possible)\b",
    re.IGNORECASE,
)
_QUOTE_CODE = re.compile(
    r"\b(?:QT|Q|QUOTE)[-_](?=[A-Z0-9]*\d)[A-Z0-9]+(?:-[A-Z0-9]+){1,4}\b",
    re.IGNORECASE,
)
_QUOTE_LOOKUP_QUERY = re.compile(
    r"\b(my|our|his|her|their)\s+(quote|quotation)s?\b|"
    r"\b(quote|quotation)s?\s+(for|with|number|code|id)\b|"
    r"\b(my\s+)?(quote|quotation)s?\b.*\b(status|details?|premium|price|amount|valid|expire|expiry|latest|current|number|code)\b|"
    r"\b(?:status|details?|premium|price|amount|valid|expire|expiry|latest|current)\b.*\b(my\s+)?(quote|quotation)s?\b",
    re.IGNORECASE,
)
_QUOTE_FOLLOWUP_QUERY = re.compile(
    r"\b(quote|quotation|premium|price|amount|coverage|valid|expire|expiry|"
    r"status|estimate|estimated|cost|when|how much|that one|this one)\b",
    re.IGNORECASE,
)
_ESTIMATE_QUERY = re.compile(
    r"\b(estimate|estimated|how much|cost|premium|price|what will|would .* cost)\b",
    re.IGNORECASE,
)
_JOKE_QUERY = re.compile(
    r"\b(?:joke|riddle|funny story|funny one|something funny)\b|\bmake me laugh\b",
    re.IGNORECASE,
)
_METADATA_QUERY_FILLER = re.compile(
    r"\b(?:give|me|only|also|please|show|tell|provide|share|what|is|are|the|a|an|"
    r"with|for|of|and|or|to|this|that|my|your|current|policy|declaration|amended|"
    r"details|information|about|as|well|above|which|gave|you)\b",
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
_NAME_LEADING_FILLER = {
    "a",
    "an",
    "about",
    "can",
    "check",
    "could",
    "find",
    "for",
    "give",
    "get",
    "i",
    "is",
    "me",
    "need",
    "of",
    "please",
    "policy",
    "show",
    "tell",
    "the",
    "to",
    "up",
    "what",
    "would",
    "you",
}


def _policyholder_name_from_message(message: str) -> str | None:
    """Extract a holder name from supported name phrases or a possessive question."""
    by_match = re.search(
        r"\bby\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){1,3})"
        r"(?=['’]s\b|\s+(?:in|during|for|with|who|has|have|purchased|bought|"
        r"policy|policies|20\d{2})\b|[.!?,]|$)",
        message,
        re.IGNORECASE,
    )
    if by_match:
        parts = by_match.group(1).split()
        while len(parts) > 2 and parts[-1].casefold() in {
            "during",
            "for",
            "in",
            "with",
        }:
            parts.pop()
        return " ".join(parts)
    subject_match = _POLICYHOLDER_SUBJECT.search(message)
    if subject_match:
        return next(group for group in subject_match.groups() if group)
    holder_match = _POLICYHOLDER_NAME.search(message)
    if holder_match:
        return holder_match.group(1)
    possessive_match = _POSSESSIVE_POLICYHOLDER_NAME.search(message)
    if possessive_match is None:
        return None
    parts = possessive_match.group(1).split()
    while parts and parts[0].casefold() in _NAME_LEADING_FILLER:
        parts.pop(0)
    return " ".join(parts) if len(parts) >= 2 else None


def _agent_name_from_message(message: str) -> str | None:
    """Extract an agent name only from an explicit agent or producer phrase."""
    for pattern in _AGENT_NAME_PATTERNS:
        match = pattern.search(message)
        if match:
            parts = re.sub(r"['’]s$", "", match.group(1).strip()).split()
            while len(parts) > 2 and parts[0].casefold() in {
                "are",
                "give",
                "list",
                "show",
                "tell",
                "the",
                "what",
                "who",
            }:
                parts.pop(0)
            return " ".join(parts)
    return None


def _requested_policy_year(message: str) -> int | None:
    """Read an explicit policy year without mistaking a policy code or revision for it."""
    normalized = _POLICY_CODE.sub(" ", message)
    normalized = _REVISION_LABEL.sub(" ", normalized)
    year_match = _POLICY_YEAR.search(normalized)
    return int(year_match.group(1)) if year_match else None


def _normalize_policy_query(message: str) -> str:
    """Normalize common policy-list typos without changing the user's stored message."""
    normalized = " ".join(message.casefold().split())
    normalized = re.sub(r"\bpolices\b|\bpolicys\b", "policies", normalized)
    return normalized


def _requested_policy_limit(message: str, *, default: int = 10) -> int:
    """Read a requested recent-policy count and cap it to the repository's safe range."""
    match = _POLICY_RESULT_COUNT.search(message)
    if match is None:
        return default
    raw_count = match.group("count") or match.group("count_before")
    if raw_count is None:
        return default
    count = _POLICY_COUNT_WORDS.get(raw_count, 0) if raw_count.isalpha() else int(raw_count)
    return max(1, min(count, 20))


def _requested_policy_status(message: str) -> str | None:
    """Map explicit policy status language to the management database enum."""
    return next(
        (status for status, pattern in _POLICY_STATUS_PATTERNS if pattern.search(message)),
        None,
    )


def _requested_claim_status(message: str) -> str | None:
    """Map explicit claim status language to the management database enum."""
    return next(
        (status for status, pattern in _CLAIM_STATUS_PATTERNS if pattern.search(message)),
        None,
    )


def _claim_status_label(status: str | None) -> str:
    """Format known claim status values without exposing enum spelling."""
    labels = {
        "partial_payment": "Partial payment",
        "working": "Working",
        "approved": "Approved",
        "review": "Under review",
        "closed": "Closed",
        "paid": "Paid",
        "open": "Open",
        "archive": "Archived",
    }
    normalized = (status or "").casefold()
    return labels.get(normalized, normalized.replace("_", " ").title() or "Unknown")


def _selection_index(message: str) -> int | None:
    """Return a zero-based numbered or ordinal clarification choice."""
    numeric_match = _SELECTION_CHOICE.fullmatch(message)
    if numeric_match:
        return int(numeric_match.group(1)) - 1
    ordinal_match = _ORDINAL_CHOICE.fullmatch(message)
    if ordinal_match is None:
        return None
    return {
        "first": 0,
        "second": 1,
        "third": 2,
        "fourth": 3,
        "fifth": 4,
    }[ordinal_match.group(1).casefold()]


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
        products: ProductQuoteRepository,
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
        self._products = products
        self._chunks = chunks
        self._manuals = manuals
        self._statuses = statuses
        self._settings = settings
        self._vision_provider = vision_provider
        self._vision_config = vision_config

    @staticmethod
    def _database_citation(source_type: str, source_id: UUID, label: str) -> dict[str, Any]:
        """Create the minimal validated citation metadata for a database answer."""
        return {
            "citation_id": "C1",
            "source_type": source_type,
            "source_id": str(source_id),
            "label": label,
        }

    @staticmethod
    def _append_product_forms(
        lines: list[str],
        details: PolicyTypeDetails,
    ) -> None:
        """Add customer-safe form, question, and shared-template summaries."""
        if details.forms:
            lines.append("\n### Forms linked to this policy type")
            for form in details.forms[:30]:
                label = str(form.get("form_code") or form.get("form_type") or "Policy form")
                parts = [label]
                if form.get("description"):
                    parts.append(str(form["description"]))
                if form.get("linked_from") == "Optional coverage" and form.get("related_name"):
                    parts.append(f"for {form['related_name']}")
                if form.get("mandatory") is True:
                    parts.append("required")
                if form.get("version_date"):
                    parts.append(f"version dated {form['version_date']:%m/%d/%Y}")
                lines.append("- " + " — ".join(parts))
        else:
            lines.append("\nNo policy forms are linked to this policy type.")

        type_labels = {
            "pre_qualification": "Pre-qualification",
            "quote": "Quote",
            "both": "Quote and application",
            "application": "Application",
        }
        grouped: dict[str, list[str]] = {}
        for question in details.questions:
            question_type = str(question.get("question_actual_type") or "")
            label = type_labels.get(question_type, "Other")
            text_value = question.get("question_text")
            if not text_value:
                continue
            required = " (required)" if question.get("is_required") else ""
            grouped.setdefault(label, []).append(f"{text_value}{required}")
        if grouped:
            lines.append("\n### Questions used in the forms")
            for label, questions in grouped.items():
                lines.append(f"\n**{label} questions:**")
                lines.extend(f"- {question}" for question in questions[:30])
        else:
            lines.append("\nNo structured form questions are configured for this type.")

        if details.templates:
            lines.append("\n### Templates available to your role")
            for template in details.templates:
                label = str(template.get("name") or "Policy template")
                if template.get("agency_name"):
                    label += f" — {template['agency_name']}"
                status_value = template.get("status")
                status = (
                    {1: "active", 2: "inactive", 3: "in progress", 4: "archived"}.get(
                        status_value, "status not specified"
                    )
                    if isinstance(status_value, int)
                    else "status not specified"
                )
                lines.append(f"- {label} ({status})")
            template_questions: dict[str, list[str]] = {}
            for row in details.template_questions:
                question_text = row.get("question_text")
                if question_text:
                    template_questions.setdefault(
                        str(row.get("template_name") or "Policy template"), []
                    ).append(str(question_text))
            for template_name, questions in template_questions.items():
                lines.append(f"\nQuestions assigned to **{template_name}**:")
                lines.extend(f"- {question}" for question in questions[:50])
        else:
            lines.append("\nNo shared templates are available to your role for this type.")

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
        history: list[Message] | None = None,
    ) -> RagContext:
        """Resolve the turn intent, enforce source scope, and return grounded evidence."""
        policy_query = _normalize_policy_query(message)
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

        context = conversation.policy_context or {}
        pending_selection = context.get("pending_selection")
        if _AGENT_COMMISSION_QUERY.search(message) or (
            isinstance(pending_selection, dict)
            and pending_selection.get("kind") == "agent_commission"
        ):
            return await self._prepare_agent_commission_context(
                message=message,
                conversation=conversation,
                user_id=user_id,
            )
        has_policy_selector = any((policy_id, revision_id, revision_label))
        contextual_person_reference = bool(
            _PERSON_PRONOUN.search(message)
            and (
                context.get("selected_holder_id")
                or context.get("policy_holder_id")
                or context.get("selected_holder_name")
            )
        )
        purchased_policy_type_question = bool(_POLICYHOLDER_TYPES_QUERY.search(message))
        policy_quote_id_question = bool(
            context.get("policy_id")
            and re.search(r"\bquote\s+(?:id|number|no\.?|code)\b", message, re.I)
        )
        has_personal_intent = (
            has_policy_selector
            or bool(_RECENT_POLICY_ACTIVITY_QUERY.search(policy_query))
            or bool(_PERSONAL_RECORD_QUERY.search(message))
            or purchased_policy_type_question
            or bool(_POLICYHOLDER_POLICY_LIST_QUERY.search(message))
            or policy_quote_id_question
            or contextual_person_reference
            or bool(_PERSONAL_TERMS.search(message))
            or bool(_POLICY_CODE.search(message))
            or _policyholder_name_from_message(message) is not None
            or bool(_requested_metadata_fields(message))
        )
        has_help_intent = bool(_HELP_TERMS.search(message))

        product_pending = context.get("product_pending")
        quote_followup = bool(
            _QUOTE_CODE.search(message)
            or _QUOTE_LOOKUP_QUERY.search(message)
            or (context.get("selected_quote_id") and _QUOTE_FOLLOWUP_QUERY.search(message))
        )
        new_quote_inquiry = bool(_NEW_QUOTE_INQUIRY.search(message)) and not (
            _QUOTE_CODE.search(message)
            or context.get("selected_quote_id")
            or policy_quote_id_question
        )
        policy_form_followup = (
            bool(
                context.get("policy_id")
                and re.search(r"\b(this|that|selected|current)\s+policy\b", message, re.I)
            )
            or bool(
                context.get("policy_id")
                and _PRODUCT_FORM_QUERY.search(message)
                and re.search(
                    r"\b(its|their|that|this)\s+(?:policy\s+)?(?:form|template|questionnaire)\b",
                    message,
                    re.I,
                )
            )
            or bool(
                context.get("policy_id")
                and _PRODUCT_FORM_QUERY.search(message)
                and not _PRODUCT_CATALOG_QUERY.search(message)
            )
            or bool(_POLICY_CODE.search(message) and _PRODUCT_FORM_QUERY.search(message))
            or bool(
                context.get("policy_id")
                and _POLICY_TYPE_QUERY.search(message)
                and not purchased_policy_type_question
            )
            or bool(
                _policyholder_name_from_message(message) and re.search(r"\bpolicy\b", message, re.I)
            )
        )
        if (
            (
                (_PRODUCT_CATALOG_QUERY.search(message) or _PRODUCT_FORM_QUERY.search(message))
                and not purchased_policy_type_question
                and not policy_quote_id_question
                and not quote_followup
                and not policy_form_followup
            )
            or new_quote_inquiry
        ) or (isinstance(product_pending, dict) and product_pending.get("kind") == "policy_type"):
            return await self._prepare_product_context(
                message=message,
                conversation=conversation,
                user_id=user_id,
            )
        if (
            (
                _QUOTE_CODE.search(message)
                or _QUOTE_LOOKUP_QUERY.search(message)
                or (isinstance(product_pending, dict) and product_pending.get("kind") == "quote")
                or (context.get("selected_quote_id") and _QUOTE_FOLLOWUP_QUERY.search(message))
            )
            and not policy_quote_id_question
            and not (has_policy_selector and _REVISION_LABEL.search(message))
        ):
            return await self._prepare_quote_context(
                message=message,
                conversation=conversation,
                user_id=user_id,
            )

        if not has_personal_intent and not has_help_intent and _JOKE_QUERY.search(message):
            return RagContext(
                intent="help",
                prompt_context="",
                citations=[],
                scope_notice=self._capability_summary(),
                conversational=True,
            )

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
                history=history,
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
                history=history,
            )
        return await self._prepare_manual_context(message, history=history)

    async def _prepare_agent_commission_context(
        self,
        *,
        message: str,
        conversation: Conversation,
        user_id: str,
    ) -> RagContext:
        """Read the INVX agent commission report for super admins only."""
        try:
            user_uuid = UUID(user_id)
        except ValueError as exc:
            raise UnauthorizedError from exc
        identity = await self._policies.get_user_identity(user_uuid)
        if identity is None:
            raise UnauthorizedError
        if identity.user_type != SUPER_ADMIN:
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback="Agent commission details are available only to super admins.",
            )

        state = conversation.policy_context or {}
        pending = state.get("pending_selection")
        agent_name = _agent_name_from_message(message)
        policy_code_match = _POLICY_CODE.search(message)
        policy_code = policy_code_match.group(0) if policy_code_match else None
        created_year = _requested_policy_year(message)
        agent_user_id: UUID | None = None

        if isinstance(pending, dict) and pending.get("kind") == "agent_commission":
            choice = _selection_index(message)
            agent_ids = pending.get("agent_user_ids", [])
            if choice is None or not isinstance(agent_ids, list) or choice >= len(agent_ids):
                return RagContext(
                    intent="personal",
                    prompt_context="",
                    citations=[],
                    fallback="Please choose one of the listed agents by number.",
                )
            try:
                agent_user_id = UUID(str(agent_ids[choice]))
            except (ValueError, IndexError):
                return RagContext(
                    intent="personal",
                    prompt_context="",
                    citations=[],
                    fallback=(
                        "I couldn’t resolve that agent choice. Please ask again by agent name."
                    ),
                )
            agent_name = str(pending.get("query_agent_name") or "") or None
            policy_code = pending.get("policy_code")
            created_year = pending.get("created_year")
        elif not agent_name and not policy_code and state.get("commission_agent_user_id"):
            try:
                agent_user_id = UUID(str(state["commission_agent_user_id"]))
                agent_name = str(state.get("commission_agent_name") or "") or None
            except ValueError:
                agent_user_id = None

        if agent_name is None and agent_user_id is None and policy_code is None:
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=(
                    "Which agent should I check? Give me the agent’s full name, or a policy "
                    "number such as `P-11-2026-4`."
                ),
            )

        commissions = await self._policies.find_agent_policy_commissions(
            user_type=identity.user_type,
            agent_name=agent_name,
            agent_user_id=agent_user_id,
            policy_code=policy_code,
            created_year=created_year,
            limit=30,
        )
        if not commissions:
            target = f" for **{agent_name}**" if agent_name else ""
            if policy_code:
                target += f" on policy `{policy_code}`"
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=f"I couldn’t find commission records{target} in the available data.",
            )

        agent_options: dict[UUID, tuple[str, str | None]] = {}
        for item in commissions:
            agent_options[item.agent_id] = (item.agent_name, item.producer_number)
        if len(agent_options) > 1:
            agent_ids = list(agent_options)
            labels = [
                f"{index}. **{name}**"
                + (f" — Producer/agency code `{producer_number}`" if producer_number else "")
                for index, (name, producer_number) in enumerate(agent_options.values(), start=1)
            ]
            state["pending_selection"] = {
                "kind": "agent_commission",
                "agent_user_ids": [str(value) for value in agent_ids],
                "query_agent_name": agent_name,
                "policy_code": policy_code,
                "created_year": created_year,
            }
            conversation.policy_context = state
            await self._session.commit()
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=(
                    "## I found multiple agents with that name\n\n"
                    + "\n".join(labels)
                    + "\n\nWhich agent do you mean? Reply with a number."
                ),
            )

        selected_agent_id = next(iter(agent_options))
        selected_agent_name = agent_options[selected_agent_id][0]
        state["commission_agent_user_id"] = str(selected_agent_id)
        state["commission_agent_name"] = selected_agent_name
        state.pop("pending_selection", None)
        conversation.policy_context = state
        await self._session.commit()

        total_commission = sum((item.commission_amount for item in commissions), Decimal("0"))
        headers = [
            "| Policy | Policy type | Commission basis | Rate | Commission |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for item in commissions:
            if item.commission_type == "PERCENTAGE" and item.commission_value is not None:
                rate = f"{item.commission_value:g}%"
            elif item.commission_type == "FLAT" and item.commission_value is not None:
                rate = f"${item.commission_value:,.2f} flat"
            else:
                rate = "No rule"
            headers.append(
                f"| `{item.policy_code}` | {item.policy_type or 'Not recorded'} | "
                f"${item.commissionable_amount:,.2f} | {rate} | "
                f"${item.commission_amount:,.2f} |"
            )
        if created_year:
            title = f"### Agent commission for {selected_agent_name} ({created_year})"
        else:
            title = f"### Agent commission for {selected_agent_name}"
        if policy_code:
            title += f" — policy `{policy_code}`"
        note = (
            "\n\nCommission amounts follow the INVX agent commission report rules, including "
            "the configured flat or percentage rate and eligible paid revision adjustments."
        )
        if len(commissions) == 30:
            note += " Showing up to 30 matching policies; add a policy number or year to narrow it."
        answer = (
            f"{title}\n\n"
            + "\n".join(headers)
            + f"\n\n**Total commission:** ${total_commission:,.2f}"
            + note
        )
        citations = [
            {
                "citation_id": f"DB{index}",
                "source_type": "policy_database",
                "policy_code": item.policy_code,
                "fields": ["agent_commission"],
            }
            for index, item in enumerate(commissions, start=1)
        ]
        return RagContext(
            intent="personal",
            prompt_context="",
            citations=citations,
            fallback=answer,
        )

    async def _prepare_product_context(
        self, *, message: str, conversation: Conversation, user_id: str
    ) -> RagContext:
        """Answer active product catalog questions and request missing selections."""
        uid = UUID(user_id)
        identity = await self._policies.get_user_identity(uid)
        if identity is None:
            raise UnauthorizedError
        state = conversation.policy_context or {}
        pending = state.get("product_pending")
        choice = _selection_index(message)
        product_id = None
        if isinstance(pending, dict) and pending.get("kind") == "policy_type":
            ids = pending.get("ids", [])
            if choice is None or not isinstance(ids, list) or choice >= len(ids):
                return RagContext(
                    "product", "", [], fallback="Please choose a listed policy type by number."
                )
            product_id = str(ids[choice])
            message = str(pending.get("query") or message)
            state["product_pending"] = None
        elif state.get("selected_policy_type_id") and (
            re.search(r"\b(this|that|same|it|its)\b", message, re.I)
            or _ESTIMATE_QUERY.search(message)
            or re.search(r"\b(the|those|same)\s+(forms?|templates?|questions?)\b", message, re.I)
        ):
            product_id = str(state["selected_policy_type_id"])
        if product_id:
            available = await self._products.find_policy_types(
                search=None, user_type=identity.user_type, limit=50
            )
            products = [p for p in available if str(p.id) == product_id]
        else:
            search = re.sub(
                r"\b(policy|policies|type|types|product|products|coverage|options?|what|which|is|are|the|a|for|about|tell|show|me|list|available|quote|quotation|premium|estimate|cost|price|will|would|my|this|that|form|forms|template|templates|question|questions|questionnaire|application|field|fields|used|asked|in|on|get|can|i|possible|new|start|want|need)\b",
                " ",
                message,
                flags=re.I,
            )
            products = await self._products.find_policy_types(
                search=" ".join(search.split()) or None, user_type=identity.user_type, limit=10
            )
        if not products:
            return RagContext(
                "product",
                "",
                [],
                fallback=(
                    "I couldn’t find that active policy type. What is its product name or "
                    "insurance line?"
                ),
            )
        if len(products) > 1:
            state["product_pending"] = {
                "kind": "policy_type",
                "ids": [str(p.id) for p in products],
                "query": message,
            }
            conversation.policy_context = state
            await self._session.commit()
            listing = "\n".join(
                f"{i}. **{p.type_name}**{f' ({p.line})' if p.line else ''}"
                for i, p in enumerate(products, 1)
            )
            return RagContext(
                "product",
                "",
                [],
                fallback=(
                    f"I found a few matching policy types. Which one do you mean?\n\n{listing}"
                ),
            )
        product = products[0]
        state["selected_policy_type_id"] = str(product.id)
        conversation.policy_context = state
        await self._session.commit()
        details = await self._products.get_policy_type_details(
            policy_type_id=product.id, user_type=identity.user_type, user_id=uid
        )
        lines = [f"## {product.type_name}"]
        if product.line:
            lines.append(f"**Insurance line:** {product.line}")
        if product.description:
            lines.append(f"\n{product.description.strip()}")
        status_label = {1: "active", 2: "inactive", 3: "in progress", 4: "archived"}.get(
            product.status, "status not specified"
        )
        lines.append(f"**Status:** {status_label.title()}")
        if product.status == 1:
            lines.append("\nAvailable for new quotations.")
        for title, rows, key in (
            ("Coverage or rating sections", details.ratings, "rating_name"),
            ("Optional coverages", details.optionals, "name"),
        ):
            values = [str(row[key]) for row in rows if row.get(key)]
            if values:
                lines.append(f"\n**{title}:**")
                lines.extend(f"- {value}" for value in values[:20])
                if len(values) > 20:
                    lines.append(f"- And {len(values) - 20} more.")
        quote_questions = [
            question
            for question in details.questions
            if question.get("question_actual_type") in {"quote", "both", "pre_qualification"}
        ]
        if _PRODUCT_FORM_QUERY.search(message):
            self._append_product_forms(lines, details)
        elif (
            _ESTIMATE_QUERY.search(message) or _NEW_QUOTE_INQUIRY.search(message)
        ) and quote_questions:
            lines.append(
                "\n### To prepare a new estimate\n"
                "Please provide the details below so the rating engine can calculate a price."
            )
            lines.extend(
                f"- {row['question_text']}" + (" *(required)*" if row.get("is_required") else "")
                for row in quote_questions
                if row.get("question_text")
            )
        if details.agency_names and identity.user_type in {
            SUPER_ADMIN,
            MANAGEMENT_STAFF,
            AGENCY_USER,
        }:
            lines.append("\n**Enabled agencies:**")
            lines.extend(f"- {name}" for name in details.agency_names[:12])
        citation = self._database_citation("policy_type_database", product.id, product.type_name)
        if product.api_code:
            citation["api_code"] = product.api_code
        return RagContext(
            "product",
            "",
            [citation],
            fallback="\n".join(lines),
        )

    async def _prepare_quote_context(
        self, *, message: str, conversation: Conversation, user_id: str
    ) -> RagContext:
        """Find only role-visible quotations and report saved premium estimates."""
        uid = UUID(user_id)
        identity = await self._policies.get_user_identity(uid)
        if identity is None:
            raise UnauthorizedError
        state = conversation.policy_context or {}
        pending = state.get("product_pending")
        quote_id = None
        choice = _selection_index(message)
        if isinstance(pending, dict) and pending.get("kind") == "quote":
            ids = pending.get("ids", [])
            if choice is None or not isinstance(ids, list) or choice >= len(ids):
                return RagContext(
                    "quote", "", [], fallback="Please choose a quotation by its number."
                )
            quote_id = UUID(str(ids[choice]))
            state["product_pending"] = None
        elif state.get("selected_quote_id"):
            quote_id = UUID(str(state["selected_quote_id"]))
        code = _QUOTE_CODE.search(message)
        quote_reference = re.search(
            r"\b(?:quote|quotation)\s+(?:number|no\.?|code|id)\s*[:#-]?\s*([A-Z0-9-]+)",
            message,
            re.I,
        )
        holder = _policyholder_name_from_message(message)
        if holder is None and state.get("selected_holder_name") and _PERSON_PRONOUN.search(message):
            holder = str(state["selected_holder_name"])
            quote_id = None
        if holder is None:
            holder_match = re.search(
                r"\b(?:for|of)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){1,3})"
                r"(?=\s+(?:quote|quotation|premium|status|details?|policy)\b|[.!?,]|$)|"
                r"^\s*([A-Z][\w'-]+\s+[A-Z][\w'-]+)(?=['’]s?\s+(?:quote|quotation)\b)",
                message,
                re.IGNORECASE,
            )
            if holder_match:
                holder = next(group for group in holder_match.groups() if group)
        search = code.group(0) if code else quote_reference.group(1) if quote_reference else holder
        if (
            quote_id is None
            and search is None
            and identity.user_type not in {POLICY_HOLDER, AGENCY_USER}
            and not re.search(r"\b(my|mine|our)\b", message, re.I)
        ):
            return RagContext(
                "quote", "", [], fallback="Which policyholder or quote number should I search for?"
            )
        quotes = await self._products.find_quotes(
            user_id=uid,
            user_type=identity.user_type,
            search=search,
            quote_id=quote_id,
            year=_requested_policy_year(message),
            limit=10,
        )
        if not quotes:
            return RagContext(
                "quote",
                "",
                [],
                fallback=(
                    "I couldn’t find a quotation in the records available to your account. "
                    "Check the name or quote number."
                ),
            )
        if len(quotes) > 1:
            holder_ids = {quote.policy_holder_id for quote in quotes if quote.policy_holder_id}
            if len(holder_ids) == 1:
                state["selected_holder_id"] = str(next(iter(holder_ids)))
                if holder:
                    state["selected_holder_name"] = holder
            state["product_pending"] = {"kind": "quote", "ids": [str(q.id) for q in quotes]}
            conversation.policy_context = state
            await self._session.commit()
            listing = "\n".join(
                f"{i}. **{q.quote_code}** — "
                f"{q.policy_type_name or 'Policy type not recorded'}"
                f"{f', {q.policy_holder_name}' if q.policy_holder_name else ''}"
                for i, q in enumerate(quotes, 1)
            )
            return RagContext(
                "quote",
                "",
                [],
                fallback=(
                    f"I found several quotations you can access. Which one do you mean?"
                    f"\n\n{listing}"
                ),
            )
        quote = quotes[0]
        if quote.policy_holder_id:
            state["selected_holder_id"] = str(quote.policy_holder_id)
            if quote.policy_holder_name:
                state["selected_holder_name"] = quote.policy_holder_name
        if quote.policy_type_id and _PRODUCT_CATALOG_QUERY.search(message):
            requested_type = re.sub(
                r"\b(policy|policies|type|types|product|products|coverage|options?|"
                r"what|which|is|are|the|a|for|about|tell|show|me|list|available|"
                r"quote|quotation|premium|estimate|cost|price|will|would|my|this|that|"
                r"take|with|if|i|could|can)\b",
                " ",
                message,
                flags=re.I,
            )
            requested_type = " ".join(requested_type.split())
            if requested_type:
                matching_types = await self._products.find_policy_types(
                    search=requested_type, user_type=identity.user_type, limit=10
                )
                if matching_types and all(
                    item.type_name.casefold() != (quote.policy_type_name or "").casefold()
                    for item in matching_types
                ):
                    return RagContext(
                        "quote",
                        "",
                        [],
                        fallback=(
                            f"Quotation {quote.quote_code} is for "
                            f"{quote.policy_type_name or 'a different policy type'}, not "
                            f"{', '.join(item.type_name for item in matching_types[:3])}. "
                            "I can estimate from the saved quotation for its linked policy "
                            "type. A new type needs its own completed quote inputs."
                        ),
                    )
        calc = await self._products.calculate_quote_snapshot(
            quote=quote, user_id=uid, user_type=identity.user_type
        )
        premium = (
            quote.premium
            if quote.premium is not None
            else (calc.premium if calc.component_count else None)
        )
        lines = [f"## Quotation `{quote.quote_code}`"]
        if quote.policy_type_name:
            lines.append(f"- **Policy type:** {quote.policy_type_name}")
        quote_status = {
            1: "Draft",
            2: "Sent to customer",
            3: "Rejected by customer",
            4: "Application in review",
            5: "Underwriter review",
            6: "Rejected by underwriter",
            7: "Approved by underwriter",
            8: "Approved",
            9: "Expired",
            11: "Sent to agent",
            12: "Approved by agent",
        }.get(quote.status, f"Status {quote.status}")
        lines.append(f"- **Status:** {quote_status}")
        if quote.policy_holder_name and identity.user_type != POLICY_HOLDER:
            lines.append(f"- **Policyholder:** {quote.policy_holder_name}")
        if premium is not None:
            lines.append("- **Saved premium estimate:** $" + format(premium, ",.2f"))
        if quote.total_coverage is not None:
            lines.append("- **Saved total coverage:** $" + format(quote.total_coverage, ",.2f"))
        if quote.valid_until:
            lines.append(f"- **Valid until:** {quote.valid_until}")
        lines.append(
            "\n> This saved estimate may change after underwriting and final policy terms."
        )
        state["selected_quote_id"] = str(quote.id)
        state["selected_policy_type_id"] = (
            str(quote.policy_type_id) if quote.policy_type_id else None
        )
        conversation.policy_context = state
        await self._session.commit()
        return RagContext(
            "quote",
            "",
            [self._database_citation("quote_database", quote.id, quote.quote_code)],
            fallback="\n".join(lines),
        )

    async def _prepare_mixed_context(
        self,
        *,
        message: str,
        conversation: Conversation,
        user_id: str,
        policy_id: UUID | None,
        revision_id: UUID | None,
        revision_label: str | None,
        history: list[Message] | None = None,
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
            help_context = await self._prepare_manual_context(
                message,
                private_names,
                history=history,
            )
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
                history=history,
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
                item.get("source_type") == "policy_database" for item in policy_context.citations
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
        history: list[Message] | None = None,
    ) -> RagContext:
        """Authorize a policy selection, persist its revision, and retrieve declaration text."""
        policy_query = _normalize_policy_query(message)
        try:
            user_uuid = UUID(user_id)
        except ValueError as exc:
            raise UnauthorizedError from exc
        identity = await self._policies.get_user_identity(user_uuid)
        if identity is None:
            raise UnauthorizedError

        if _RECENT_POLICY_ACTIVITY_QUERY.search(policy_query):
            policy_limit = _requested_policy_limit(policy_query)
            policies = await self._policies.get_recent_policy_activity(
                user_id=user_uuid,
                user_type=identity.user_type,
                limit=policy_limit,
            )
            if policies:
                lines = [
                    f"- **`{policy.policy_code}`** · **{policy.status.replace('_', ' ').title()}**"
                    f" · Added {policy.created_at:%m/%d/%Y}"
                    for policy in policies
                ]
                answer = (
                    f"### Most recently recorded policies (up to {policy_limit})\n\n"
                    + "\n".join(lines)
                )
            else:
                answer = "I found no policy records in the policies available to your account."
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[
                    {
                        "citation_id": "DB1",
                        "source_type": "policy_database",
                        "fields": ["policy_code", "status", "created_at"],
                    }
                ],
                fallback=answer,
            )

        if _RECENT_CLAIMS_QUERY.search(message):
            claim_status = _requested_claim_status(message)
            claims = await self._policies.get_recent_claims(
                user_id=user_uuid,
                user_type=identity.user_type,
                claim_status=claim_status,
                limit=10,
            )
            claim_label = f"{_claim_status_label(claim_status).lower()} " if claim_status else ""
            if claims:
                claim_lines = []
                for claim in claims:
                    claim_date = (
                        f" · {claim.created_at:%m/%d/%Y}" if claim.created_at is not None else ""
                    )
                    claim_lines.append(
                        f"- **{claim.claim_code or 'Claim'}** · Policy `{claim.policy_code}` · "
                        f"**{_claim_status_label(claim.status)}**{claim_date}"
                    )
                answer = (
                    "### Recent claim statuses (last 90 days)\n\n" + "\n".join(claim_lines)
                )
            else:
                answer = (
                    f"I found no {claim_label}claims filed in the last 90 days within the "
                    "policies available to your account."
                )
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[
                    {
                        "citation_id": "DB1",
                        "source_type": "policy_database",
                        "fields": ["claim_status", "policy_code"],
                    }
                ],
                fallback=answer,
            )

        code_match = _POLICY_CODE.search(message)
        holder_name = _policyholder_name_from_message(message)
        policy_year = _requested_policy_year(message)
        policy_status = _requested_policy_status(message)
        active_only = policy_status == "ACTIVE" or bool(_ACTIVE_POLICY_REQUEST.search(message))
        context = conversation.policy_context or {}
        use_latest = bool(_LATEST_REQUEST.search(message))
        requested_policy_id = policy_id
        pending = context.get("pending_selection")
        selected_document_ids: list[UUID] | None = None
        if isinstance(pending, dict) and pending.get("kind") == "holder_choice":
            choice = _selection_index(message)
            candidate_ids = pending.get("holder_ids", [])
            if choice is not None and isinstance(candidate_ids, list):
                if 0 <= choice < len(candidate_ids):
                    try:
                        context["selected_holder_id"] = str(UUID(str(candidate_ids[choice])))
                    except ValueError:
                        context["selected_holder_id"] = None
                    context["pending_selection"] = None
                    conversation.policy_context = context
                    await self._session.commit()
                    message = str(pending.get("query") or "Tell me about this policyholder")
                    code_match = _POLICY_CODE.search(message)
                    holder_name = _policyholder_name_from_message(message)
                    policy_year = _requested_policy_year(message)
                    policy_status = _requested_policy_status(message)
                    active_only = policy_status == "ACTIVE" or bool(
                        _ACTIVE_POLICY_REQUEST.search(message)
                    )
                    use_latest = bool(_LATEST_REQUEST.search(message))
                else:
                    return RagContext(
                        intent="personal",
                        prompt_context="",
                        citations=[],
                        fallback="Please choose one of the listed policyholders by number.",
                    )
            elif _PERSON_PRONOUN.search(message):
                return RagContext(
                    intent="personal",
                    prompt_context="",
                    citations=[],
                    fallback=(
                        "I found more than one matching person. Which policyholder do you mean? "
                        "Please reply with one of the listed numbers."
                    ),
                )
        if isinstance(pending, dict) and pending.get("kind") == "document":
            choice = _selection_index(message)
            candidate_ids = pending.get("document_ids", [])
            if choice is not None and isinstance(candidate_ids, list):
                if 0 <= choice < len(candidate_ids):
                    try:
                        selected_document_ids = [UUID(str(candidate_ids[choice]))]
                    except ValueError:
                        selected_document_ids = None
                    if selected_document_ids is not None:
                        context["pending_selection"] = None
                        conversation.policy_context = context
                        await self._session.commit()
                        message = str(pending.get("query") or "Summarize this policy document")
                else:
                    return RagContext(
                        intent="personal",
                        prompt_context="",
                        citations=[],
                        fallback=(
                            "Please choose one of the listed document numbers, such as 1 or 2."
                        ),
                    )
        if isinstance(pending, dict) and pending.get("kind") == "holder":
            holder_reply = message.strip()
            if re.fullmatch(r"[\w'-]+(?:\s+[\w'-]+){1,3}", holder_reply):
                message = f"policy for {holder_reply}. {pending.get('query', '')}"
                context["pending_selection"] = None
                conversation.policy_context = context
                await self._session.commit()
                code_match = _POLICY_CODE.search(message)
                holder_name = _policyholder_name_from_message(message) or holder_reply
                policy_year = _requested_policy_year(message)
                policy_status = _requested_policy_status(message)
                active_only = policy_status == "ACTIVE" or bool(
                    _ACTIVE_POLICY_REQUEST.search(message)
                )
                use_latest = bool(_LATEST_REQUEST.search(message))
        if isinstance(pending, dict) and pending.get("kind") == "policy":
            choice = _selection_index(message)
            if choice is not None:
                candidate_ids = pending.get("policy_ids", [])
                holder_ids = pending.get("holder_ids", [])
                if isinstance(candidate_ids, list) and 0 <= choice < len(candidate_ids):
                    try:
                        requested_policy_id = UUID(str(candidate_ids[choice]))
                    except ValueError:
                        requested_policy_id = None
                    if requested_policy_id is not None:
                        context["pending_selection"] = None
                        conversation.policy_context = context
                        await self._session.commit()
                        message = str(pending.get("query") or "Tell me about this policy")
                        code_match = _POLICY_CODE.search(message)
                        holder_name = _policyholder_name_from_message(message)
                        policy_year = _requested_policy_year(message)
                        policy_status = _requested_policy_status(message)
                        active_only = policy_status == "ACTIVE" or bool(
                            _ACTIVE_POLICY_REQUEST.search(message)
                        )
                        if isinstance(holder_ids, list) and choice < len(holder_ids):
                            context["selected_holder_id"] = str(holder_ids[choice])
                else:
                    return RagContext(
                        intent="personal",
                        prompt_context="",
                        citations=[],
                        fallback="Please choose one of the listed policy numbers, such as 1 or 2.",
                    )
        if requested_policy_id is None and not code_match and not holder_name and not use_latest:
            try:
                requested_policy_id = UUID(str(context.get("policy_id")))
            except (ValueError, TypeError):
                requested_policy_id = None

        policy_code = code_match.group(0) if code_match else None
        selected_holder = context.get("selected_holder_id") or context.get("policy_holder_id")
        matching_holders: list[Any] = []
        if context.get("selected_holder_id"):
            try:
                selected_holder_id = UUID(str(context["selected_holder_id"]))
                holder_ids = [selected_holder_id]
            except ValueError:
                holder_ids = []
        elif holder_name:
            matching_holders = await self._policies.find_policyholders_by_name(holder_name)
            holder_ids = [holder.id for holder in matching_holders]
        elif selected_holder:
            try:
                holder_ids = [UUID(str(selected_holder))]
            except ValueError:
                holder_ids = []
        elif identity.user_type == POLICY_HOLDER:
            holder_ids = [user_uuid]
        else:
            holder_ids = [None]

        holder_filter = None if None in holder_ids else holder_ids
        list_policies = getattr(self._policies, "find_allowed_policies", None)
        if callable(list_policies):
            matching_policies = await list_policies(
                user_id=user_uuid,
                user_type=identity.user_type,
                policy_id=requested_policy_id,
                policy_code=policy_code,
                policy_holder_ids=holder_filter,
                policy_year=policy_year,
                active_only=active_only,
                policy_status=policy_status,
                newest_first=(
                    use_latest
                    or (
                        requested_policy_id is None
                        and policy_code is None
                        and holder_name is None
                    )
                )
                and len(matching_holders) <= 1,
                limit=21,
            )
        else:
            get_one_policy = getattr(self._policies, "get_allowed_policy", None)
            matching_policy = (
                await get_one_policy(
                    user_id=user_uuid,
                    user_type=identity.user_type,
                    policy_id=requested_policy_id,
                    policy_code=policy_code,
                    policy_holder_id=holder_ids[0] if holder_ids else None,
                )
                if callable(get_one_policy)
                else None
            )
            matching_policies = [matching_policy] if matching_policy is not None else []

        matching_holder_ids = list(
            dict.fromkeys(item.policy_holder_id for item in matching_policies)
        )
        if not (holder_name and len(matching_holder_ids) > 1):
            if use_latest and len(matching_policies) > 1:
                matching_policies = [max(matching_policies, key=lambda item: item.created_at)]
            else:
                ordinal_match = _ORDINAL_POLICY.search(message)
                ordinal = {
                    "first": 0,
                    "second": 1,
                    "third": 2,
                    "fourth": 3,
                    "fifth": 4,
                }
                if ordinal_match and ordinal[ordinal_match.group(1).casefold()] < len(
                    matching_policies
                ):
                    matching_policies = [
                        matching_policies[ordinal[ordinal_match.group(1).casefold()]]
                    ]

        if holder_name and len(matching_holder_ids) > 1:
            holder_options: list[str] = []
            for holder_id in matching_holder_ids[:5]:
                holder_identity = await self._policies.get_user_identity(holder_id)
                holder_policies = [
                    item for item in matching_policies if item.policy_holder_id == holder_id
                ]
                holder_label = (
                    holder_identity.names[0]
                    if holder_identity and holder_identity.names
                    else "Policyholder"
                )
                policy_labels = ", ".join(f"`{item.policy_code}`" for item in holder_policies[:3])
                holder_options.append(
                    f"{len(holder_options) + 1}. **{holder_label}** — "
                    f"{len(holder_policies)} matching policies"
                    + (f": {policy_labels}" if policy_labels else "")
                )
            conversation.policy_context = {
                **context,
                "pending_selection": {
                    "kind": "holder_choice",
                    "holder_ids": [str(item) for item in matching_holder_ids[:5]],
                    "query": message,
                },
            }
            await self._session.commit()
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=(
                    "## Which policyholder do you mean?\n\n"
                    + "\n".join(holder_options)
                    + "\n\nReply with the number."
                ),
            )

        portfolio_holder_id: UUID | None = None
        if len(matching_holder_ids) == 1:
            portfolio_holder_id = matching_holder_ids[0]
        elif len(matching_holders) == 1:
            portfolio_holder_id = matching_holders[0].id
        elif identity.user_type == POLICY_HOLDER:
            portfolio_holder_id = user_uuid
        elif selected_holder:
            try:
                portfolio_holder_id = UUID(str(selected_holder))
            except ValueError:
                portfolio_holder_id = None

        if portfolio_holder_id is not None:
            context["selected_holder_id"] = str(portfolio_holder_id)
            if holder_name:
                context["selected_holder_name"] = holder_name
            conversation.policy_context = context

        if portfolio_holder_id is not None and _POLICY_COUNT_QUERY.search(message):
            await self._session.commit()
            count = await self._policies.count_allowed_policies(
                user_id=user_uuid,
                user_type=identity.user_type,
                policy_holder_id=portfolio_holder_id,
                policy_status=policy_status,
            )
            count_label = policy_status.replace("_", " ").title() if policy_status else "Purchased"
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[
                    {
                        "citation_id": "DB1",
                        "source_type": "policy_database",
                        "source_id": str(portfolio_holder_id),
                        "fields": ["policy_count"],
                    }
                ],
                fallback=(
                    f"**{count_label} policies:** {count}\n\n"
                    "Counted from the policy records available to this account."
                ),
            )

        claims_across_portfolio = bool(
            _POLICYHOLDER_CLAIMS_QUERY.search(message)
            or _CLAIM_COUNT_QUERY.search(message)
            or _CLAIM_STATUS_QUERY.search(message)
        ) and (
            bool(re.search(r"\b(?:any|all|their|his|her|user's|users)\s+polic", message, re.I))
            or bool(_POSSESSIVE_POLICYHOLDER_NAME.search(message))
            or (portfolio_holder_id is not None and bool(_PERSON_PRONOUN.search(message)))
        )
        if portfolio_holder_id is not None and claims_across_portfolio:
            await self._session.commit()
            claim_status = _requested_claim_status(message)
            if _CLAIM_STATUS_QUERY.search(message) and not _CLAIM_COUNT_QUERY.search(message):
                claims = await self._policies.get_policyholder_claims(
                    user_id=user_uuid,
                    user_type=identity.user_type,
                    policy_holder_id=portfolio_holder_id,
                    claim_status=claim_status,
                )
                if claims:
                    details = [
                        f"- **{item.claim_code or 'Claim'}** · Policy `{item.policy_code}` · "
                        f"**{_claim_status_label(item.status)}**"
                        + (f" · {item.claim_type.title()} claim" if item.claim_type else "")
                        for item in claims[:10]
                    ]
                    answer = "### Claims across the policies I can access\n\n" + "\n".join(details)
                elif claim_status:
                    answer = (
                        f"I found no {_claim_status_label(claim_status).lower()} claims "
                        "across the policies I can access for this user."
                    )
                else:
                    answer = "I found no claims across the policies I can access for this user."
                return RagContext(
                    intent="personal",
                    prompt_context="",
                    citations=[
                        {
                            "citation_id": "DB1",
                            "source_type": "policy_database",
                            "source_id": str(portfolio_holder_id),
                            "fields": ["claim_status"],
                        }
                    ],
                    fallback=answer,
                )
            count = await self._policies.count_policyholder_claims(
                user_id=user_uuid,
                user_type=identity.user_type,
                policy_holder_id=portfolio_holder_id,
                claim_status=claim_status,
            )
            claim_label = f"{_claim_status_label(claim_status)} " if claim_status else ""
            answer = (
                f"**{claim_label}claims:** {count} across the policies available to this account."
                if count
                else f"**No {claim_label.lower()}claims found** across the policies "
                "available to this account."
            )
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[
                    {
                        "citation_id": "DB1",
                        "source_type": "policy_database",
                        "source_id": str(portfolio_holder_id),
                        "fields": ["claim_count"],
                    }
                ],
                fallback=answer,
            )

        if portfolio_holder_id is not None and _POLICYHOLDER_TYPES_QUERY.search(message):
            await self._session.commit()
            types = await self._policies.get_policyholder_policy_types(
                user_id=user_uuid,
                user_type=identity.user_type,
                policy_holder_id=portfolio_holder_id,
            )
            if not types:
                answer = (
                    "No purchased policies were found in the records available to this account."
                )
            else:
                answer = "### Purchased policy types\n\n" + "\n".join(
                    f"- **{type_name or 'Type not recorded'}** — `{policy_code}`"
                    + (f" · {status.replace('_', ' ').title()}" if status else "")
                    for policy_code, type_name, status in types
                )
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[
                    {
                        "citation_id": "DB1",
                        "source_type": "policy_database",
                        "source_id": str(portfolio_holder_id),
                        "fields": ["policy_types"],
                    }
                ],
                fallback=answer,
            )

        if len(matching_policies) > 1 and requested_policy_id is None and policy_code is None:
            shown = matching_policies[:5]
            labels: list[str] = []
            holder_labels: list[str] = []
            for matched_policy in shown:
                holder_identity = await self._policies.get_user_identity(
                    matched_policy.policy_holder_id
                )
                holder_labels.append(str(matched_policy.policy_holder_id))
                holder_name_label = (
                    holder_identity.names[0]
                    if holder_identity and holder_identity.names
                    else "Policyholder"
                )
                start = (
                    matched_policy.effective_date.strftime("%m/%d/%Y")
                    if matched_policy.effective_date
                    else "date unavailable"
                )
                end = (
                    matched_policy.expiry_date.strftime("%m/%d/%Y")
                    if matched_policy.expiry_date
                    else "date unavailable"
                )
                state = matched_policy.status or "Unknown status"
                labels.append(
                    f"{len(labels) + 1}. **{matched_policy.policy_code}** — "
                    f"**{holder_name_label}** · **{state.replace('_', ' ').title()}** · "
                    f"{start}–{end}"
                )
            query = message
            if len(matching_policies) > len(shown):
                tail = "I found more matches. Add a year or status to narrow the list."
            else:
                tail = "Which one should I use? Reply with its number."
            conversation.policy_context = {
                **context,
                "pending_selection": {
                    "kind": "policy",
                    "policy_ids": [str(item.id) for item in shown],
                    "holder_ids": holder_labels,
                    "query": query,
                },
            }
            await self._session.commit()
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=(
                    "## I found several matching policies\n\n" + "\n".join(labels) + "\n\n" + tail
                ),
            )

        if not matching_policies:
            conversation.policy_context = {}
            await self._session.commit()
            if holder_name:
                clarification = (
                    f"I couldn’t find an accessible policy for {holder_name}. Could you try a "
                    "different spelling or add another clue, such as a year, policy code, or "
                    "policy ID?"
                )
            elif policy_year is not None or active_only:
                clarification = (
                    "I couldn’t find an accessible policy matching those filters. Could you "
                    "share the policyholder’s name or another clue?"
                )
            else:
                clarification = (
                    "I couldn’t find an accessible policy from those details. Could you share "
                    "the policyholder’s name or another reference?"
                )
            return RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback=clarification,
            )

        policy = matching_policies[0]
        policy_holder_id = policy.policy_holder_id
        if holder_name and len(matching_holders) > 1 and len(matching_policies) == 1:
            policy_holder_id = matching_policies[0].policy_holder_id
        context["selected_holder_id"] = str(policy_holder_id)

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
            selected_label = (
                next((group for group in label_match.groups() if group), None)
                if label_match
                else None
            )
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
            "selected_holder_id": str(policy.policy_holder_id),
            "selected_holder_name": holder_name or context.get("selected_holder_name"),
            "revision_id": str(revision.id),
            "revision_label": revision.revision_label,
        }
        await self._session.commit()

        if _POLICY_INSIGHT_QUERY.search(message) or _PRODUCT_FORM_QUERY.search(message):
            insights = await self._policies.get_policy_insights(
                policy_id=policy.id,
                revision_id=revision.id,
                user_type=identity.user_type,
            )
            if insights is not None:
                if _PRODUCT_FORM_QUERY.search(message):
                    if insights.policy_type_id is None:
                        answer = "I couldn’t verify which policy type is linked to this policy."
                    else:
                        product_details = await self._products.get_policy_type_details(
                            policy_type_id=insights.policy_type_id,
                            user_type=identity.user_type,
                            user_id=user_uuid,
                        )
                        form_lines = [f"## Forms and questions for `{policy.policy_code}`"]
                        self._append_product_forms(form_lines, product_details)
                        answer = "\n".join(form_lines)
                elif re.search(r"\boptional\s+liabilit", message, re.I):
                    selected_options = [
                        (name, description, optional_type)
                        for name, description, optional_type in insights.optional_coverages
                        if "liabil" in (optional_type or "").casefold()
                        or "liabil" in name.casefold()
                        or "liabil" in (description or "").casefold()
                    ]
                    answer = (
                        f"### Optional liability coverages on `{policy.policy_code}`\n\n"
                        + "\n".join(
                            f"- **{name}** — {description}" if description else f"- **{name}**"
                            for name, description, _ in selected_options
                        )
                        if selected_options
                        else (
                            f"No optional liability coverages are recorded on "
                            f"`{policy.policy_code}`."
                        )
                    )
                elif re.search(r"\boptional\s+coverages?\b|\bendorsements?\b", message, re.I):
                    selected_options = list(insights.optional_coverages)
                    answer = (
                        f"### Optional coverages on `{policy.policy_code}`\n\n"
                        + "\n".join(
                            f"- **{name}** — {description}" if description else f"- **{name}**"
                            for name, description, _ in selected_options
                        )
                        if selected_options
                        else f"No optional coverages are recorded on `{policy.policy_code}`."
                    )
                elif re.search(r"\bpayment\s+(?:method|mode)\b", message, re.I):
                    if insights.payment_method:
                        answer = (
                            f"**Payment method on `{policy.policy_code}`:** "
                            f"{insights.payment_method}."
                        )
                    elif insights.payment_mode:
                        answer = (
                            f"**Payment mode on `{policy.policy_code}`:** {insights.payment_mode}."
                        )
                    else:
                        answer = f"No payment method is recorded on `{policy.policy_code}`."
                elif re.search(r"\badditional\s+insured", message, re.I):
                    number = insights.additional_insured_count
                    answer = f"**Additional insureds on `{policy.policy_code}`:** {number}"
                elif re.search(r"\bclaims?\b", message, re.I):
                    if _CLAIM_STATUS_QUERY.search(message) and not _CLAIM_COUNT_QUERY.search(
                        message
                    ):
                        claim_status = _requested_claim_status(message)
                        claims = await self._policies.get_policy_claims(
                            policy_id=policy.id,
                            claim_status=claim_status,
                        )
                        if claims:
                            details = [
                                f"- **{item.claim_code or 'Claim'}** — "
                                f"**{_claim_status_label(item.status)}**"
                                + (f" · {item.claim_type.title()} claim" if item.claim_type else "")
                                for item in claims[:10]
                            ]
                            answer = f"### Claims on `{policy.policy_code}`\n\n" + "\n".join(
                                details
                            )
                        elif claim_status:
                            answer = (
                                f"No {_claim_status_label(claim_status).lower()} claims were found "
                                f"on `{policy.policy_code}`."
                            )
                        else:
                            answer = f"I found no claims on policy {policy.policy_code}."
                    else:
                        claim_status = _requested_claim_status(message)
                        number = (
                            len(
                                await self._policies.get_policy_claims(
                                    policy_id=policy.id,
                                    claim_status=claim_status,
                                )
                            )
                            if claim_status
                            else insights.claim_count
                        )
                        claim_heading = (
                            f"{_claim_status_label(claim_status)} claims"
                            if claim_status
                            else "Claims"
                        )
                        answer = (
                            f"**{claim_heading} on `{policy.policy_code}`:** {number}"
                            if number
                            else f"No claims are recorded on `{policy.policy_code}`."
                        )
                elif _POLICY_TYPE_QUERY.search(message):
                    answer = (
                        f"**Policy type for `{policy.policy_code}`:** {insights.policy_type}"
                        if insights.policy_type
                        else f"I couldn’t verify the policy type for `{policy.policy_code}`."
                    )
                else:
                    answer = ""
                if answer:
                    return RagContext(
                        intent="personal",
                        prompt_context="",
                        citations=[
                            {
                                "citation_id": "DB1",
                                "source_type": "policy_database",
                                "source_id": str(policy.id),
                                "policy_id": str(policy.id),
                                "policy_code": policy.policy_code,
                                "revision_id": str(revision.id),
                                "revision_label": revision.revision_label,
                                "fields": ["policy_insights"],
                            }
                        ],
                        fallback=answer,
                        redact_values=(*redact_names, policy.policy_code),
                    )

        retrieval_query = self._contextual_retrieval_query(
            message,
            history,
            intent="personal",
            policy_id=policy.id,
            revision_id=revision.id,
        )

        metadata: PolicyMetadata | None = None
        metadata_fields = _requested_metadata_fields(message)
        if metadata_fields:
            metadata = await self._policies.get_policy_metadata(
                policy_id=policy.id,
                revision_id=revision.id,
            )
            if metadata and "quote_id" in metadata_fields and metadata.quote_id:
                quotes = await self._products.find_quotes(
                    user_id=user_uuid,
                    user_type=identity.user_type,
                    quote_id=metadata.quote_id,
                    limit=1,
                )
                if quotes:
                    metadata = replace(metadata, quote_code=quotes[0].quote_code)
            metadata_answer = _format_policy_metadata(metadata, metadata_fields)
            if metadata_answer is not None and metadata is not None:
                if _POLICY_TYPE_QUERY.search(message):
                    metadata_answer += (
                        "\n- **Policy type:** I couldn’t verify this from the policy record "
                        "available to me."
                    )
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
                            "quote_code": metadata.quote_code,
                            "quote_id": str(metadata.quote_id) if metadata.quote_id else None,
                            "revision_id": str(metadata.revision_id),
                            "revision_label": metadata.revision_label,
                            "fields": list(metadata_fields),
                        }
                    ],
                    fallback=metadata_answer,
                    redact_values=(*redact_names, policy.policy_code),
                )
            if metadata and "quote_id" in metadata_fields and metadata.quote_id:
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
                    fallback=(
                        f"I found policy `{metadata.policy_code}`, but couldn’t retrieve its "
                        "quotation reference code for your account."
                    ),
                    redact_values=(*redact_names, policy.policy_code),
                )

        if metadata is None:
            metadata = await self._policies.get_policy_metadata(
                policy_id=policy.id,
                revision_id=revision.id,
            )

        documents = await self._policies.get_visible_policy_documents(
            policy_id=policy.id,
            revision_id=revision.id,
        )
        if selected_document_ids is not None:
            documents = [item for item in documents if item.id in selected_document_ids]
        requested_document_kind = next(
            (kind for kind, pattern in _DOCUMENT_KINDS.items() if pattern.search(message)),
            None,
        )
        if requested_document_kind is not None and selected_document_ids is None:
            matching_documents = [
                item
                for item in documents
                if requested_document_kind
                in " ".join(value for value in (item.doc_code, item.name) if value).casefold()
            ]
            if len(matching_documents) > 1:
                shown_documents = matching_documents[:5]
                labels = [
                    f"{index}. {item.doc_code or requested_document_kind.title()} — {item.name}"
                    for index, item in enumerate(shown_documents, start=1)
                ]
                conversation.policy_context = {
                    **conversation.policy_context,
                    "pending_selection": {
                        "kind": "document",
                        "document_ids": [str(item.id) for item in shown_documents],
                        "query": message,
                    },
                }
                await self._session.commit()
                return RagContext(
                    intent="personal",
                    prompt_context="",
                    citations=[],
                    fallback=(
                        f"I found several {requested_document_kind}s for this policy revision:\n"
                        + "\n".join(labels)
                        + "\nWhich one should I use? Reply with its number."
                    ),
                )
            if matching_documents:
                documents = matching_documents
            else:
                available = [
                    f"{item.doc_code or 'document'} — {item.name}" for item in documents[:5]
                ]
                suffix = (
                    " Available files: " + "; ".join(available)
                    if available
                    else " No visible files are attached to this revision."
                )
                return self._include_policy_identity(
                    RagContext(
                        intent="personal",
                        prompt_context="",
                        citations=[],
                        fallback=(
                            f"I couldn’t find a visible {requested_document_kind} for this "
                            f"policy revision.{suffix}"
                        ),
                        redact_values=(*redact_names, policy.policy_code),
                    ),
                    policy=policy,
                    revision_id=revision.id,
                    revision_label=revision.revision_label,
                    policyholder_name=(
                        policyholder_identity.names[0] if policyholder_identity else None
                    ),
                    metadata=metadata,
                )
        if not documents:
            return self._include_policy_identity(
                RagContext(
                    intent="personal",
                    prompt_context="",
                    citations=[],
                    fallback=(
                        "I could not find a visible policy document for the selected revision."
                    ),
                    scope_notice=(
                        "No visible policy documents were available for this revision. Answer "
                        "only from the structured policy-record fields supplied."
                    ),
                    redact_values=(*redact_names, policy.policy_code),
                ),
                policy=policy,
                revision_id=revision.id,
                revision_label=revision.revision_label,
                policyholder_name=(
                    policyholder_identity.names[0] if policyholder_identity else None
                ),
                metadata=metadata,
            )
        indexable_documents = []
        skipped_documents = 0
        for document in documents:
            if not document.file_path:
                continue
            try:
                pdf_bytes = await self._download_document(document.file_path)
                content_hash = pdf_extraction_hash(pdf_bytes)
                await self._ensure_policy_vectors(
                    document_id=document.id,
                    policy=policy,
                    pdf_bytes=pdf_bytes,
                    content_hash=content_hash,
                    document_title=f"{document.doc_code or 'Policy document'}: {document.name}",
                )
                indexable_documents.append(document)
            except AppError as exc:
                skipped_documents += 1
                logger.warning(
                    "related_policy_document_skipped",
                    document_id=str(document.id),
                    error_code=exc.code,
                )

        if not indexable_documents:
            rag_context = RagContext(
                intent="personal",
                prompt_context="",
                citations=[],
                fallback="I could not read the visible policy documents for this revision.",
                scope_notice=(
                    "No related document text could be read. Answer only from the structured "
                    "policy-record fields supplied."
                ),
                redact_values=(*redact_names, policy.policy_code),
            )
            return self._include_policy_identity(
                rag_context,
                policy=policy,
                revision_id=revision.id,
                revision_label=revision.revision_label,
                policyholder_name=(
                    policyholder_identity.names[0] if policyholder_identity else None
                ),
                metadata=metadata,
            )

        query_vector = await self._embedding.embed_query(
            _redact_retrieval_query(retrieval_query, redact_names, policy.policy_code)
        )
        found = await self._chunks.search(
            embedding=query_vector,
            dimensions=self._embedding.dimensions,
            embedding_model_id=self._embedding.model_id,
            tenant_id=policy.policy_holder_id,
            policy_id=policy.id,
            source_ids=[document.id for document in indexable_documents],
            query=message,
            distance_metric=self._embedding.distance_metric,
        )
        document_by_id = {document.id: document for document in indexable_documents}
        found = [
            replace(
                chunk,
                metadata={
                    **chunk.metadata,
                    "document_name": document_by_id[chunk.source_id].name,
                    "doc_code": document_by_id[chunk.source_id].doc_code,
                },
            )
            for chunk in found
            if chunk.source_id in document_by_id
        ]
        rag_context = self._format_context(
            "personal",
            found,
            policy=policy,
            revision_id=revision.id,
            revision_label=revision.revision_label,
            redact_values=(*redact_names, policy.policy_code),
        )
        if skipped_documents and rag_context.scope_notice is None:
            rag_context = replace(
                rag_context,
                scope_notice=(
                    "Some related policy documents could not be read. Use only the supplied "
                    "policy record and retrieved document excerpts."
                ),
            )
        return self._include_policy_identity(
            rag_context,
            policy=policy,
            revision_id=revision.id,
            revision_label=revision.revision_label,
            policyholder_name=(policyholder_identity.names[0] if policyholder_identity else None),
            metadata=metadata,
        )

    @staticmethod
    def _include_policy_identity(
        context: RagContext,
        *,
        policy: PublicPolicy,
        revision_id: UUID,
        revision_label: str | None,
        policyholder_name: str | None,
        metadata: PolicyMetadata | None = None,
    ) -> RagContext:
        """Pair retrieved declaration excerpts with the authorized DB selection facts."""
        if metadata is None and (not context.citations or not context.prompt_context):
            return context

        facts = [f"Policy ID: {policy.policy_code}"]
        fields = ["policy_id"]
        if policyholder_name:
            facts.insert(0, f"Policyholder: {policyholder_name}")
            fields.insert(0, "policyholder")
        if revision_label:
            facts.append(f"Revision: {revision_label}")
            fields.append("revision")
        if metadata is not None:

            def format_date(value: datetime | None) -> str | None:
                return value.strftime("%m/%d/%Y") if value is not None else None

            if metadata.effective_date is not None and metadata.expiration_date is not None:
                facts.append(
                    "Effective dates: "
                    f"{format_date(metadata.effective_date)} – "
                    f"{format_date(metadata.expiration_date)}"
                )
                fields.append("effective_dates")
            if metadata.total_premium is not None:
                facts.append(f"Total property premium: ${metadata.total_premium:,.2f}")
                fields.append("total_property_premium")
            if metadata.status:
                facts.append(f"Policy status: {metadata.status.replace('_', ' ').title()}")
                fields.append("policy_status")
            current_state = metadata.current_state
            if current_state:
                facts.append(f"Policy lifecycle: {current_state.replace('_', ' ').title()}")
                fields.append("current_state")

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
            "fields": fields,
        }
        document_context = context.prompt_context
        if document_context:
            document_context = re.sub(r"\[C(\d+)\]", shift_citation, document_context)
        return RagContext(
            intent=context.intent,
            prompt_context=(
                "[C1] AUTHORIZED POLICY RECORD:\n"
                + "\n".join(facts)
                + (f"\n\n{document_context}" if document_context else "")
            ),
            citations=[policy_citation, *context.citations],
            fallback=None if metadata is not None else context.fallback,
            scope_notice=context.scope_notice,
            redact_values=context.redact_values,
            conversational=context.conversational,
        )

    @staticmethod
    def _contextual_retrieval_query(
        message: str,
        history: list[Message] | None,
        *,
        intent: str,
        policy_id: UUID | None = None,
        revision_id: UUID | None = None,
    ) -> str:
        """Add the last same-scope user topic to short follow-ups for semantic retrieval."""
        if not history:
            return message
        followup = len(message.split()) <= 8 or bool(
            re.search(
                r"\b(it|that|this|those|these|above|same|again|more|also|then|earlier|"
                r"previous|what about|which one|for it|from there|shorter|simpler)\b",
                message,
                re.IGNORECASE,
            )
        )
        if not followup:
            return message

        prior_turns = history
        if prior_turns and prior_turns[-1].role == "user" and prior_turns[-1].content == message:
            prior_turns = prior_turns[:-1]

        pending_user: str | None = None
        matching_questions: list[str] = []
        for item in prior_turns:
            if item.role == "user":
                pending_user = item.content
                continue
            if item.role != "assistant":
                continue

            source_matches = False
            for citation in item.citations or []:
                if policy_id is None:
                    source_matches = citation.get("source_type") == "manual_document"
                else:
                    source_matches = citation.get("policy_id") == str(policy_id) and citation.get(
                        "revision_id"
                    ) == str(revision_id)
                if source_matches:
                    break
            if item.intent == intent and source_matches and pending_user:
                matching_questions.append(pending_user)
            pending_user = None

        if not matching_questions:
            return message
        return f"Previous same-scope question: {matching_questions[-1]}\nFollow-up: {message}"

    async def _prepare_manual_context(
        self,
        message: str,
        redact_values: tuple[str, ...] = (),
        *,
        history: list[Message] | None = None,
    ) -> RagContext:
        """Retrieve published manual chunks using a null tenant filter."""
        documents = await self._manuals.list_published()
        for document in documents:
            await self._ensure_manual_vectors(document)
        retrieval_query = self._contextual_retrieval_query(
            message,
            history,
            intent="help",
        )
        query_vector = await self._embedding.embed_query(
            _redact_retrieval_query(retrieval_query, redact_values)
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
        document_title: str = "Policy document",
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
                title=document_title,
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
            raw_chunks = [
                (value, page, section, {})
                for value, page, section in chunks_from_pages(pages)
            ]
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
                    {},
                )
                for value, page, section, _, _ in await self._chunks.list_source_text(
                    source_type="manual_document",
                    source_id=source_document.id,
                    embedding_model_id=previous_model_id,
                )
            ]
        else:
            raw_chunks = structured_manual_chunks(module_content)
        if not raw_chunks:
            return
        stored_chunks: list[tuple[str, int | None, str | None, dict[str, Any], int]] = [
            (
                value,
                page,
                section,
                {
                    "title": source_document.title,
                    "flow_key": source_document.flow_key,
                    "version": source_document.version,
                    "source_format": (
                        "pdf" if module_content.get("source_format") == "pdf"
                        else "structured_manual"
                    ),
                    **location,
                },
                count_tokens(value),
            )
            for value, page, section, location in raw_chunks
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
            if intent == "help":
                return RagContext(
                    intent=intent,
                    prompt_context="",
                    citations=[],
                    scope_notice=(
                        "The available help guides do not support a specific answer to this "
                        "request. Do not guess or add product facts. Acknowledge the request and "
                        "ask which screen, action, or step the user means."
                    ),
                    conversational=True,
                    redact_values=redact_values,
                )
            if intent == "personal" and policy is not None:
                return RagContext(
                    intent=intent,
                    prompt_context="",
                    citations=[],
                    fallback=(
                        "I couldn’t find that detail in the selected policy documents. Which "
                        "coverage, limit, or section would you like me to check?"
                    ),
                    scope_notice=(
                        "No relevant passage was retrieved from the selected revision's visible "
                        "policy documents. Do not infer quotation, questionnaire, or coverage "
                        "details that are not in the supplied policy record."
                    ),
                    redact_values=redact_values,
                )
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
                if chunk.metadata.get("doc_code"):
                    citation["doc_code"] = chunk.metadata["doc_code"]
                if chunk.metadata.get("document_name"):
                    citation["document_name"] = chunk.metadata["document_name"]
            elif chunk.source_type == "manual_document":
                citation["document_title"] = chunk.metadata.get("title", "Help manual")
                citation["document_version"] = chunk.metadata.get("version")
                page_fragment = (
                    f"#page={chunk.page_number}" if chunk.page_number is not None else ""
                )
                citation["source_url"] = (
                    f"/api/v1/chat/sources/manuals/{chunk.source_id}{page_fragment}"
                )
                citation["excerpt"] = chunk.chunk_text[:500]
                if chunk.metadata.get("section_id"):
                    citation["section_id"] = chunk.metadata["section_id"]
                if chunk.metadata.get("heading_path"):
                    citation["heading_path"] = chunk.metadata["heading_path"]
            citations.append(citation)
            document_label = " — ".join(
                str(value)
                for value in (
                    chunk.metadata.get("doc_code"),
                    chunk.metadata.get("document_name"),
                )
                if value
            )
            source_prefix = f"{document_label}\n" if document_label else ""
            blocks.append(f"[{reference}] {source_prefix}{chunk.chunk_text}")
        return RagContext(
            intent=intent,
            prompt_context="\n\n".join(blocks),
            citations=citations,
            redact_values=redact_values,
        )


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
    for pattern in (
        _POLICYHOLDER_NAME,
        _POSSESSIVE_POLICYHOLDER_NAME,
        _POLICY_CODE,
        _REVISION_LABEL,
    ):
        remainder = pattern.sub(" ", remainder)
    remainder = _POLICY_TYPE_QUERY.sub(" ", remainder)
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

    current_state = metadata.current_state
    values: dict[str, str | None] = {
        "policy_id": metadata.policy_code,
        "quote_id": metadata.quote_code,
        "effective_dates": (
            f"{format_date(metadata.effective_date)} – {format_date(metadata.expiration_date)}"
            if metadata.effective_date is not None and metadata.expiration_date is not None
            else None
        ),
        "revision": metadata.revision_label,
        "policy_status": (metadata.status.replace("_", " ").title() if metadata.status else None),
        "current_state": current_state.replace("_", " ").title() if current_state else None,
        "total_property_premium": (
            f"${metadata.total_premium:,.2f}" if metadata.total_premium is not None else None
        ),
    }
    if any(values.get(field) is None for field in fields):
        return None

    labels = {
        "policy_id": "Policy ID",
        "quote_id": "Quote ID",
        "effective_dates": "Effective dates",
        "revision": "Revision",
        "policy_status": "Policy status",
        "current_state": "Current state",
        "total_property_premium": "Total Property Premium",
    }
    return "\n".join(f"- **{labels[field]}:** {values[field]}" for field in fields)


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
