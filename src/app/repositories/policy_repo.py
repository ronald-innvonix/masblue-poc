"""Read policy identities and visible declaration files from the public schema."""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import Select, String, cast, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.public_policy import (
    PublicAgencyPolicyholder,
    PublicAgencyStaff,
    PublicPolicy,
    PublicPolicyDocument,
    PublicPolicyRevision,
    PublicUser,
)

SUPER_ADMIN = "1"
MANAGEMENT_STAFF = "2"
AGENCY_USER = "3"
POLICY_HOLDER = "4"


@dataclass(frozen=True, slots=True)
class PublicUserIdentity:
    """Contain only identity fields required for authorization and PII masking."""

    user_type: str
    names: tuple[str, ...]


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

    async def get_allowed_policy(
        self,
        *,
        user_id: UUID,
        user_type: str,
        policy_id: UUID | None = None,
        policy_code: str | None = None,
    ) -> PublicPolicy | None:
        """Return the newest matching non-deleted policy within the caller's scope."""
        query: Select[tuple[PublicPolicy]] = select(PublicPolicy).where(
            PublicPolicy.deleted_at.is_(None),
        )
        if policy_id is not None:
            query = query.where(PublicPolicy.id == policy_id)
        if policy_code is not None:
            query = query.where(PublicPolicy.policy_code.ilike(policy_code))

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
            query = query.where(PublicPolicyRevision.revision_label.ilike(revision_label))
        result = await self._session.execute(
            query.order_by(
                PublicPolicyRevision.created_at.desc(), PublicPolicyRevision.id.desc()
            ).limit(1)
        )
        return result.scalar_one_or_none()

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
