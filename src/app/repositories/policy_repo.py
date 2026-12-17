"""Read policy identities and visible declaration files from the public schema."""

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

import structlog
from sqlalchemy import Select, String, and_, cast, func, or_, select, text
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
    quote_id: UUID | None = None
    quote_code: str | None = None


@dataclass(frozen=True, slots=True)
class PolicyInsights:
    """Contain structured, policy-scoped facts from the management database."""

    policy_type_id: UUID | None
    policy_type: str | None
    payment_method: str | None
    payment_mode: str | None
    claim_count: int
    additional_insured_count: int
    optional_coverages: tuple[tuple[str, str | None, str | None], ...]


@dataclass(frozen=True, slots=True)
class ClaimSummary:
    """Contain only claim fields needed to answer role-scoped status questions."""

    claim_code: str | None
    claim_type: str | None
    status: str | None
    policy_code: str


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
        """Find exact active policyholders first, then bounded partial-name matches."""
        normalized = " ".join(full_name.casefold().split())
        identity_filter = and_(
            cast(PublicUser.type, String) == POLICY_HOLDER,
            cast(PublicUser.is_active, String) == "1",
            cast(PublicUser.is_block, String) == "2",
            PublicUser.deleted_at.is_(None),
        )
        result = await self._session.execute(
            select(PublicUser)
            .where(
                identity_filter,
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
            .limit(20)
        )
        exact_matches = list(result.scalars().all())
        if exact_matches:
            return exact_matches

        tokens = [token for token in normalized.split() if len(token) > 1]
        if len(tokens) < 2:
            return []
        combined_name = func.lower(
            func.concat_ws(
                " ",
                PublicUser.name,
                PublicUser.first_name,
                PublicUser.last_name,
            )
        )
        result = await self._session.execute(
            select(PublicUser)
            .where(
                identity_filter,
                *(combined_name.contains(token, autoescape=True) for token in tokens),
            )
            .order_by(PublicUser.name.asc(), PublicUser.id.asc())
            .limit(20)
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
        policy_holder_ids: list[UUID] | None = None,
        policy_year: int | None = None,
        active_only: bool = False,
    ) -> PublicPolicy | None:
        """Return one matching non-deleted policy within the caller's scope."""
        matches = await self.find_allowed_policies(
            user_id=user_id,
            user_type=user_type,
            policy_id=policy_id,
            policy_code=policy_code,
            policy_holder_id=policy_holder_id,
            policy_holder_ids=policy_holder_ids,
            policy_year=policy_year,
            active_only=active_only,
            newest_first=True,
            limit=1,
        )
        return matches[0] if matches else None

    async def find_allowed_policies(
        self,
        *,
        user_id: UUID,
        user_type: str,
        policy_id: UUID | None = None,
        policy_code: str | None = None,
        policy_holder_id: UUID | None = None,
        policy_holder_ids: list[UUID] | None = None,
        policy_year: int | None = None,
        active_only: bool = False,
        policy_status: str | None = None,
        newest_first: bool = False,
        limit: int = 20,
    ) -> list[PublicPolicy]:
        """List matching policies after applying the caller's existing access scope."""
        query: Select[tuple[PublicPolicy]] = select(PublicPolicy).where(
            PublicPolicy.deleted_at.is_(None),
        )
        if policy_id is not None:
            query = query.where(PublicPolicy.id == policy_id)
        if policy_code is not None:
            query = query.where(PublicPolicy.policy_code.ilike(policy_code))
        if policy_holder_id is not None:
            query = query.where(PublicPolicy.policy_holder_id == policy_holder_id)
        if policy_holder_ids is not None:
            query = query.where(PublicPolicy.policy_holder_id.in_(policy_holder_ids))
        if policy_year is not None:
            year_start = func.make_date(policy_year, 1, 1)
            next_year_start = func.make_date(policy_year + 1, 1, 1)
            query = query.where(
                and_(
                    PublicPolicy.effective_date < next_year_start,
                    PublicPolicy.expiry_date >= year_start,
                )
            )
        if policy_status is not None:
            query = query.where(
                func.upper(cast(PublicPolicy.status, String)) == policy_status.upper()
            )
        elif active_only:
            query = query.where(func.upper(cast(PublicPolicy.status, String)) == "ACTIVE")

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
            return []

        result = await self._session.execute(
            query.order_by(
                *(
                    (PublicPolicy.created_at.desc(), PublicPolicy.id.desc())
                    if newest_first
                    else (
                        PublicPolicy.effective_date.asc().nulls_last(),
                        PublicPolicy.created_at.desc(),
                        PublicPolicy.id.desc(),
                    )
                )
            ).limit(max(1, min(limit, 100)))
        )
        return list(result.scalars().all())

    async def count_allowed_policies(
        self,
        *,
        user_id: UUID,
        user_type: str,
        policy_holder_id: UUID | None = None,
        policy_holder_ids: list[UUID] | None = None,
        policy_status: str | None = None,
    ) -> int:
        """Count non-deleted policies visible to the caller and optional holder filter."""
        query = select(func.count(PublicPolicy.id)).where(PublicPolicy.deleted_at.is_(None))
        if policy_holder_id is not None:
            query = query.where(PublicPolicy.policy_holder_id == policy_holder_id)
        if policy_holder_ids is not None:
            query = query.where(PublicPolicy.policy_holder_id.in_(policy_holder_ids))
        if policy_status is not None:
            query = query.where(
                func.upper(cast(PublicPolicy.status, String)) == policy_status.upper()
            )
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
            return 0
        result = await self._session.execute(query)
        return int(result.scalar_one())

    async def get_policyholder_policy_types(
        self,
        *,
        user_id: UUID,
        user_type: str,
        policy_holder_id: UUID,
    ) -> list[tuple[str, str | None, str | None]]:
        """Return purchased policy types visible to the caller for one policyholder."""
        if user_type == SUPER_ADMIN:
            scope = "TRUE"
        elif user_type == MANAGEMENT_STAFF:
            scope = (
                "p.policy_holder_id IN (SELECT aph.user_id "
                "FROM public.agency_policyholders aph "
                "JOIN public.agency_staffs staff ON staff.id = aph.staff_id "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL "
                "AND aph.deleted_at IS NULL)"
            )
        elif user_type == AGENCY_USER:
            scope = (
                "p.agent_id IN (SELECT staff.id FROM public.agency_staffs staff "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL)"
            )
        elif user_type == POLICY_HOLDER:
            scope = "p.policy_holder_id = :user_id"
        else:
            return []
        result = await self._session.execute(
            text(
                "SELECT p.policy_code, product.type_name, "
                "CAST(p.status AS TEXT) AS policy_status "
                "FROM public.policies p "
                "JOIN LATERAL (SELECT revision.policy_type_id "
                "FROM public.policy_revisions revision "
                "WHERE revision.policy_id = p.id AND revision.deleted_at IS NULL "
                "ORDER BY revision.created_at DESC, revision.id DESC LIMIT 1) latest ON TRUE "
                "JOIN public.policy_types product ON product.id = latest.policy_type_id "
                "WHERE p.deleted_at IS NULL AND p.policy_holder_id = :holder_id "
                f"AND {scope} "
                "ORDER BY product.type_name, p.policy_code"
            ),
            {"user_id": user_id, "holder_id": policy_holder_id},
        )
        return [
            (row["policy_code"], row["type_name"], row["policy_status"])
            for row in result.mappings().all()
        ]

    async def count_policyholder_claims(
        self,
        *,
        user_id: UUID,
        user_type: str,
        policy_holder_id: UUID,
        claim_status: str | None = None,
    ) -> int:
        """Count non-deleted claims on policies the caller may access for one holder."""
        if user_type == SUPER_ADMIN:
            scope = "TRUE"
        elif user_type == MANAGEMENT_STAFF:
            scope = (
                "p.policy_holder_id IN (SELECT aph.user_id "
                "FROM public.agency_policyholders aph "
                "JOIN public.agency_staffs staff ON staff.id = aph.staff_id "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL "
                "AND aph.deleted_at IS NULL)"
            )
        elif user_type == AGENCY_USER:
            scope = (
                "p.agent_id IN (SELECT staff.id FROM public.agency_staffs staff "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL)"
            )
        elif user_type == POLICY_HOLDER:
            scope = "p.policy_holder_id = :user_id"
        else:
            return 0
        status_filter = ""
        params: dict[str, object] = {"user_id": user_id, "holder_id": policy_holder_id}
        if claim_status is not None:
            status_filter = "AND LOWER(CAST(claim.claim_status AS TEXT)) = :claim_status "
            params["claim_status"] = claim_status.casefold()
        result = await self._session.execute(
            text(
                "SELECT COUNT(claim.id) FROM public.claims claim "
                "JOIN public.policies p ON p.id = claim.policy_id "
                "WHERE claim.deleted_at IS NULL AND p.deleted_at IS NULL "
                "AND p.policy_holder_id = :holder_id "
                f"{status_filter}AND {scope}"
            ),
            params,
        )
        return int(result.scalar_one())

    async def get_policyholder_claims(
        self,
        *,
        user_id: UUID,
        user_type: str,
        policy_holder_id: UUID,
        claim_status: str | None = None,
    ) -> list[ClaimSummary]:
        """List claims across a policyholder's policies within the caller's role scope."""
        if user_type == SUPER_ADMIN:
            scope = "TRUE"
        elif user_type == MANAGEMENT_STAFF:
            scope = (
                "p.policy_holder_id IN (SELECT aph.user_id "
                "FROM public.agency_policyholders aph "
                "JOIN public.agency_staffs staff ON staff.id = aph.staff_id "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL "
                "AND aph.deleted_at IS NULL)"
            )
        elif user_type == AGENCY_USER:
            scope = (
                "p.agent_id IN (SELECT staff.id FROM public.agency_staffs staff "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL)"
            )
        elif user_type == POLICY_HOLDER:
            scope = "p.policy_holder_id = :user_id"
        else:
            return []
        status_filter = ""
        params: dict[str, object] = {"user_id": user_id, "holder_id": policy_holder_id}
        if claim_status is not None:
            status_filter = "AND LOWER(CAST(claim.claim_status AS TEXT)) = :claim_status "
            params["claim_status"] = claim_status.casefold()
        result = await self._session.execute(
            text(
                "SELECT claim.claims_code, claim.claim_type, "
                "CAST(claim.claim_status AS TEXT) AS claim_status, "
                "p.policy_code "
                "FROM public.claims claim "
                "JOIN public.policies p ON p.id = claim.policy_id "
                "WHERE claim.deleted_at IS NULL AND p.deleted_at IS NULL "
                "AND p.policy_holder_id = :holder_id "
                f"{status_filter}AND {scope} "
                "ORDER BY claim.created_at DESC, claim.id DESC LIMIT 100"
            ),
            params,
        )
        return [
            ClaimSummary(
                claim_code=row["claims_code"],
                claim_type=row["claim_type"],
                status=row["claim_status"],
                policy_code=row["policy_code"],
            )
            for row in result.mappings().all()
        ]

    async def get_policy_claims(
        self, *, policy_id: UUID, claim_status: str | None = None
    ) -> list[ClaimSummary]:
        """List claim statuses for a policy already authorized by find_allowed_policies."""
        status_filter = ""
        params: dict[str, object] = {"policy_id": policy_id}
        if claim_status is not None:
            status_filter = "AND LOWER(CAST(claim.claim_status AS TEXT)) = :claim_status "
            params["claim_status"] = claim_status.casefold()
        result = await self._session.execute(
            text(
                "SELECT claim.claims_code, claim.claim_type, "
                "CAST(claim.claim_status AS TEXT) AS claim_status, "
                "p.policy_code "
                "FROM public.claims claim "
                "JOIN public.policies p ON p.id = claim.policy_id "
                "WHERE claim.deleted_at IS NULL AND p.deleted_at IS NULL "
                "AND p.id = :policy_id "
                f"{status_filter}"
                "ORDER BY claim.created_at DESC, claim.id DESC LIMIT 100"
            ),
            params,
        )
        return [
            ClaimSummary(
                claim_code=row["claims_code"],
                claim_type=row["claim_type"],
                status=row["claim_status"],
                policy_code=row["policy_code"],
            )
            for row in result.mappings().all()
        ]

    async def get_policy_insights(
        self,
        *,
        policy_id: UUID,
        revision_id: UUID,
        user_type: str,
    ) -> PolicyInsights | None:
        """Read selected coverages, claims, payment label, and insured count for one policy."""
        result = await self._session.execute(
            text(
                "SELECT revision.policy_type_id, product.type_name AS policy_type, "
                "policy.payment_method, "
                "policy.payment_mode, revision.quote_id, "
                "(SELECT COUNT(*) FROM public.claims claim "
                " WHERE claim.policy_id = policy.id AND claim.deleted_at IS NULL) AS claim_count, "
                "(SELECT COUNT(*) FROM public.quotes_additional_insured insured "
                " WHERE insured.quote_id = revision.quote_id AND insured.deleted_at IS NULL) "
                " AS additional_insured_count "
                "FROM public.policies policy "
                "JOIN public.policy_revisions revision ON revision.policy_id = policy.id "
                " AND revision.id = :revision_id AND revision.deleted_at IS NULL "
                "LEFT JOIN public.policy_types product ON product.id = revision.policy_type_id "
                "WHERE policy.id = :policy_id AND policy.deleted_at IS NULL"
            ),
            {"policy_id": policy_id, "revision_id": revision_id},
        )
        row = result.mappings().one_or_none()
        if row is None:
            return None
        can_see_company_only = user_type in {SUPER_ADMIN, MANAGEMENT_STAFF}
        optional_result = await self._session.execute(
            text(
                "SELECT DISTINCT configuration.name, configuration.description, "
                "configuration.type "
                "FROM public.policy_revisions revision "
                "JOIN public.quote_properties property ON property.quote_id = revision.quote_id "
                " AND property.deleted_at IS NULL "
                "JOIN public.quote_properties_optionals selected "
                " ON selected.property_id = property.id AND selected.deleted_at IS NULL "
                "JOIN public.policy_type_optionals configuration "
                " ON configuration.id = selected.pt_optional_id "
                "WHERE revision.id = :revision_id "
                "AND configuration.deleted_at IS NULL "
                "AND (:can_see_company_only OR "
                "COALESCE(configuration.is_company_used_only, FALSE) = FALSE) "
                "UNION "
                "SELECT DISTINCT configuration.name, configuration.description, "
                "configuration.type "
                "FROM public.policy_revisions revision "
                "JOIN public.quote_policy_wides selected ON selected.quote_id = revision.quote_id "
                " AND selected.deleted_at IS NULL "
                "JOIN public.policy_type_optionals configuration "
                " ON configuration.id = selected.pt_optional_id "
                "WHERE revision.id = :revision_id "
                "AND configuration.deleted_at IS NULL "
                "AND (:can_see_company_only OR "
                "COALESCE(configuration.is_company_used_only, FALSE) = FALSE) "
                "ORDER BY name"
            ),
            {"revision_id": revision_id, "can_see_company_only": can_see_company_only},
        )
        optional_coverages = tuple(
            (item["name"], item["description"], item["type"])
            for item in optional_result.mappings().all()
        )
        return PolicyInsights(
            policy_type_id=row["policy_type_id"],
            policy_type=row["policy_type"],
            payment_method=row["payment_method"],
            payment_mode=row["payment_mode"],
            claim_count=int(row["claim_count"]),
            additional_insured_count=int(row["additional_insured_count"]),
            optional_coverages=optional_coverages,
        )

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
                    PublicPolicyRevision.quote_id,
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
                        PublicPolicyRevision.quote_id,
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
        if len(row) == 12:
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
                quote_id,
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
                quote_id,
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
            quote_id=quote_id,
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
