"""Read policy identities and visible declaration files from the public schema."""

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

import structlog
from sqlalchemy import Select, String, and_, cast, func, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.public_policy import (
    PublicAgencyPolicyholder,
    PublicAgencyStaff,
    PublicPolicy,
    PublicPolicyDocument,
    PublicPolicyRevision,
    PublicPolicyTerm,
    PublicUser,
)

logger = structlog.get_logger(__name__)

SUPER_ADMIN = "1"
MANAGEMENT_STAFF = "2"
AGENCY_USER = "3"
POLICY_HOLDER = "4"


@dataclass(frozen=True, slots=True)
class PublicUserIdentity:
    """Contain only identity fields required for authorization and PII masking."""

    user_type: str
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PolicyMetadata:
    """Structured, role-authorized policy and revision facts from public tables."""

    policy_id: UUID
    policy_code: str
    total_premium: Decimal | None
    effective_date: datetime | None
    expiration_date: datetime | None
    status: str | None
    current_state: str | None
    revision_id: UUID
    revision_label: str | None


class PolicyRepository:
    """Encapsulate read-only policy access checks and declaration resolution."""

    def __init__(self, session: AsyncSession) -> None:
        """Store the request-scoped asynchronous database session."""
        self._session = session

    async def get_user_identity(self, user_id: UUID) -> PublicUserIdentity | None:
        """Return an active user's role and names for authorization and PII masking."""
        result = await self._session.execute(
            select(PublicUser).where(
                PublicUser.id == user_id,
                cast(PublicUser.is_active, String) == "1",
                cast(PublicUser.is_block, String) == "2",
                PublicUser.deleted_at.is_(None),
            )
        )
        user = result.scalar_one_or_none()
        if user is None:
            return None
        names = tuple(
            value.strip()
            for value in (user.name, user.first_name, user.last_name)
            if value and value.strip()
        )
        return PublicUserIdentity(user_type=user.type, names=names)

    async def find_policyholders_by_name(self, full_name: str) -> list[PublicUser]:
        """Find active policyholders by exact full name without widening DB access."""
        normalized = " ".join(full_name.casefold().split())
        result = await self._session.execute(
            select(PublicUser).where(
                cast(PublicUser.type, String) == POLICY_HOLDER,
                cast(PublicUser.is_active, String) == "1",
                cast(PublicUser.is_block, String) == "2",
                PublicUser.deleted_at.is_(None),
                or_(
                    func.lower(func.trim(PublicUser.name)) == normalized,
                    func.lower(
                        func.trim(
                            func.concat_ws(
                                " ",
                                PublicUser.first_name,
                                PublicUser.last_name,
                            )
                        )
                    )
                    == normalized,
                ),
            )
        )
        return list(result.scalars().all())

    async def get_allowed_policy(
        self,
        *,
        user_id: UUID,
        user_type: str,
        policy_id: UUID | None = None,
        policy_code: str | None = None,
        policy_holder_id: UUID | None = None,
    ) -> PublicPolicy | None:
        """Return the newest matching non-deleted policy within the caller's scope."""
        query: Select[tuple[PublicPolicy]] = select(PublicPolicy).where(
            PublicPolicy.deleted_at.is_(None),
        )
        if policy_id is not None:
            query = query.where(PublicPolicy.id == policy_id)
        if policy_code is not None:
            query = query.where(PublicPolicy.policy_code.ilike(policy_code))
        if policy_holder_id is not None:
            query = query.where(PublicPolicy.policy_holder_id == policy_holder_id)

        if user_type == POLICY_HOLDER:
            query = query.where(PublicPolicy.policy_holder_id == user_id)
        elif user_type == MANAGEMENT_STAFF:
            staff_ids = select(PublicAgencyStaff.id).where(
                PublicAgencyStaff.user_id == user_id,
                PublicAgencyStaff.deleted_at.is_(None),
            )
            buyer_ids = select(PublicAgencyPolicyholder.user_id).where(
                PublicAgencyPolicyholder.staff_id.in_(staff_ids),
                PublicAgencyPolicyholder.deleted_at.is_(None),
            )
            query = query.where(PublicPolicy.policy_holder_id.in_(buyer_ids))
        elif user_type == AGENCY_USER:
            staff_ids = select(PublicAgencyStaff.id).where(
                PublicAgencyStaff.user_id == user_id,
                PublicAgencyStaff.deleted_at.is_(None),
            )
            query = query.where(PublicPolicy.agent_id.in_(staff_ids))
        elif user_type != SUPER_ADMIN:
            return None

        result = await self._session.execute(
            query.order_by(PublicPolicy.created_at.desc(), PublicPolicy.id.desc()).limit(1)
        )
        return result.scalar_one_or_none()

    async def get_revision(
        self,
        *,
        policy_id: UUID,
        revision_id: UUID | None = None,
        revision_label: str | None = None,
    ) -> PublicPolicyRevision | None:
        """Return the requested revision or newest non-deleted revision, paid or not."""
        query = select(PublicPolicyRevision).where(
            PublicPolicyRevision.policy_id == policy_id,
            PublicPolicyRevision.deleted_at.is_(None),
        )
        if revision_id is not None:
            query = query.where(PublicPolicyRevision.id == revision_id)
        elif revision_label is not None:
            exact_label = PublicPolicyRevision.revision_label.ilike(revision_label)
            number_match = re.fullmatch(
                r"\s*(?:revision|rev|r)?\s*0*(\d+)\s*",
                revision_label,
                flags=re.IGNORECASE,
            )
            if number_match:
                revision_number = number_match.group(1)
                number_pattern = (
                    rf"(^|[^[:alnum:]])(revision|rev|r)?[[:space:]._-]*0*"
                    rf"{revision_number}([^0-9]|$)"
                )
                query = query.where(
                    or_(
                        exact_label,
                        PublicPolicyRevision.revision_label.op("~*")(number_pattern),
                    )
                )
            else:
                query = query.where(exact_label)
        result = await self._session.execute(
            query.order_by(
                PublicPolicyRevision.created_at.desc(), PublicPolicyRevision.id.desc()
            ).limit(1)
        )
        return result.scalar_one_or_none()

    async def get_policy_metadata(
        self,
        *,
        policy_id: UUID,
        revision_id: UUID,
    ) -> PolicyMetadata | None:
        """Read only fields for an already-authorized policy and selected revision."""
        try:
            result = await self._session.execute(
                select(
                    PublicPolicy.id,
                    PublicPolicy.policy_code,
                    PublicPolicy.total_premium,
                    PublicPolicy.effective_date,
                    PublicPolicy.expiry_date,
                    cast(PublicPolicy.status, String),
                    cast(PublicPolicy.current_policy_status, String),
                    PublicPolicyRevision.id,
                    PublicPolicyRevision.revision_label,
                    PublicPolicyTerm.effective_date,
                    PublicPolicyTerm.expiration_date,
                )
                .join(
                    PublicPolicyRevision,
                    and_(
                        PublicPolicyRevision.policy_id == PublicPolicy.id,
                        PublicPolicyRevision.id == revision_id,
                        PublicPolicyRevision.deleted_at.is_(None),
                    ),
                )
                .outerjoin(
                    PublicPolicyTerm,
                    and_(
                        PublicPolicyTerm.id == PublicPolicyRevision.policy_term_id,
                        PublicPolicyTerm.deleted_at.is_(None),
                    ),
                )
                .where(
                    PublicPolicy.id == policy_id,
                    PublicPolicy.deleted_at.is_(None),
                )
            )
        except SQLAlchemyError as exc:
            # Retry the policy and revision tables if this read-only role cannot read terms.
            await self._session.rollback()
            logger.warning(
                "policy_metadata_lookup_failed",
                error_type=type(exc).__name__,
                fallback="policy_and_revision_only",
            )
            try:
                result = await self._session.execute(
                    select(
                        PublicPolicy.id,
                        PublicPolicy.policy_code,
                        PublicPolicy.total_premium,
                        PublicPolicy.effective_date,
                        PublicPolicy.expiry_date,
                        cast(PublicPolicy.status, String),
                        cast(PublicPolicy.current_policy_status, String),
                        PublicPolicyRevision.id,
                        PublicPolicyRevision.revision_label,
                    )
                    .join(
                        PublicPolicyRevision,
                        and_(
                            PublicPolicyRevision.policy_id == PublicPolicy.id,
                            PublicPolicyRevision.id == revision_id,
                            PublicPolicyRevision.deleted_at.is_(None),
                        ),
                    )
                    .where(
                        PublicPolicy.id == policy_id,
                        PublicPolicy.deleted_at.is_(None),
                    )
                )
            except SQLAlchemyError as fallback_exc:
                await self._session.rollback()
                logger.warning(
                    "policy_metadata_fallback_failed",
                    error_type=type(fallback_exc).__name__,
                )
                return None

        row = result.one_or_none()
        if row is None:
            return None
        if len(row) == 11:
            (
                selected_policy_id,
                policy_code,
                total_premium,
                policy_effective_date,
                policy_expiration_date,
                status,
                current_state,
                selected_revision_id,
                revision_label,
                term_effective_date,
                term_expiration_date,
            ) = row
        else:
            (
                selected_policy_id,
                policy_code,
                total_premium,
                policy_effective_date,
                policy_expiration_date,
                status,
                current_state,
                selected_revision_id,
                revision_label,
            ) = row
            term_effective_date = None
            term_expiration_date = None
        return PolicyMetadata(
            policy_id=selected_policy_id,
            policy_code=policy_code,
            total_premium=total_premium,
            effective_date=term_effective_date or policy_effective_date,
            expiration_date=term_expiration_date or policy_expiration_date,
            status=status,
            current_state=current_state,
            revision_id=selected_revision_id,
            revision_label=revision_label,
        )

    async def get_visible_declaration(
        self,
        *,
        policy_id: UUID,
        revision_id: UUID,
    ) -> PublicPolicyDocument | None:
        """Return the newest visible declaration file without filtering document status."""
        result = await self._session.execute(
            select(PublicPolicyDocument)
            .where(
                PublicPolicyDocument.policy_id == policy_id,
                PublicPolicyDocument.policy_revision_id == revision_id,
                cast(PublicPolicyDocument.type, String) == "file",
                PublicPolicyDocument.doc_code == "declaration",
                PublicPolicyDocument.is_visible_for_policyholder.is_(True),
                PublicPolicyDocument.deleted_at.is_(None),
                PublicPolicyDocument.file_path.is_not(None),
            )
            .order_by(PublicPolicyDocument.created_at.desc(), PublicPolicyDocument.id.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_visible_policy_documents(
        self,
        *,
        policy_id: UUID,
        revision_id: UUID,
    ) -> list[PublicPolicyDocument]:
        """Return every visible, non-deleted file attached to an authorized revision."""
        result = await self._session.execute(
            select(PublicPolicyDocument)
            .where(
                PublicPolicyDocument.policy_id == policy_id,
                PublicPolicyDocument.policy_revision_id == revision_id,
                cast(PublicPolicyDocument.type, String) == "file",
                PublicPolicyDocument.is_visible_for_policyholder.is_(True),
                PublicPolicyDocument.deleted_at.is_(None),
                PublicPolicyDocument.file_path.is_not(None),
            )
            .order_by(PublicPolicyDocument.created_at.desc(), PublicPolicyDocument.id.desc())
        )
        return list(result.scalars().all())
