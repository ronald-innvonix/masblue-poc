"""Read-only access to policy catalog and quotation data owned by INVX."""

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories.policy_repo import (
    AGENCY_USER,
    MANAGEMENT_STAFF,
    POLICY_HOLDER,
    SUPER_ADMIN,
)


@dataclass(frozen=True, slots=True)
class PolicyTypeRecord:
    """Public catalog fields for one currently selectable policy type version."""

    id: UUID
    root_id: UUID
    type_name: str
    api_code: str | None
    line: str | None
    description: str | None
    status: int
    version_date: str | None


@dataclass(frozen=True, slots=True)
class PolicyTypeDetails:
    """Return customer-safe coverages, questionnaire questions, forms, and templates."""

    ratings: list[dict[str, Any]]
    optionals: list[dict[str, Any]]
    questions: list[dict[str, Any]]
    forms: list[dict[str, Any]]
    templates: list[dict[str, Any]]
    template_questions: list[dict[str, Any]]
    agency_names: list[str]


@dataclass(frozen=True, slots=True)
class QuoteRecord:
    """Role-authorized quote identity and saved backend-calculated totals."""

    id: UUID
    quote_code: str
    policy_type_id: UUID | None
    policy_type_name: str | None
    policy_holder_id: UUID | None
    policy_holder_name: str | None
    status: int
    premium: Decimal | None
    total_coverage: Decimal | None
    valid_until: str | None
    created_at: str | None
    effective_date: str | None
    expiry_date: str | None


@dataclass(frozen=True, slots=True)
class QuoteCalculation:
    """Recomputed totals from the backend's persisted pricing components."""

    premium: Decimal
    coverage_limit: Decimal
    property_count: int
    component_count: int


class ProductQuoteRepository:
    """Query product and quote tables without writing to the management database."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def find_policy_types(
        self,
        *,
        search: str | None,
        user_type: str,
        limit: int = 10,
    ) -> list[PolicyTypeRecord]:
        """Return the latest non-archived version for matching policy type families."""
        predicates: list[str] = []
        params: dict[str, object] = {
            "limit": max(1, min(limit, 50)),
            "admin": user_type == SUPER_ADMIN,
        }
        if user_type != SUPER_ADMIN:
            predicates.append("version.status = 1")
        else:
            predicates.append("version.status <> 4")

        search_terms = [term for term in (search or "").split() if len(term) > 1][:8]
        if search_terms:
            term_conditions: list[str] = []
            for index, term in enumerate(search_terms):
                key = f"search_{index}"
                params[key] = f"%{term}%"
                term_conditions.append(
                    f"(matched.type_name ILIKE :{key} OR matched.api_code ILIKE :{key} "
                    f"OR matched.description ILIKE :{key})"
                )
            predicates.append(
                "EXISTS (SELECT 1 FROM type_tree matched_tree "
                "JOIN public.policy_types matched ON matched.id = matched_tree.version_id "
                "WHERE matched_tree.ancestor_id = root_map.root_id "
                "AND matched_tree.parent_id IS NULL AND matched.deleted_at IS NULL "
                f"AND ({' OR '.join(term_conditions)}))"
            )

        statement = text(
            "WITH RECURSIVE type_tree(version_id, ancestor_id, parent_id) AS ("
            "  SELECT id, id, parent_id FROM public.policy_types WHERE deleted_at IS NULL "
            "  UNION ALL "
            "  SELECT type_tree.version_id, parent.id, parent.parent_id "
            "  FROM type_tree JOIN public.policy_types parent "
            "    ON parent.id = type_tree.parent_id AND parent.deleted_at IS NULL"
            "), root_map AS ("
            "  SELECT version_id, ancestor_id AS root_id FROM type_tree "
            "  WHERE parent_id IS NULL"
            "), ranked AS ("
            "  SELECT version.id, root_map.root_id, version.type_name, version.api_code, "
            "         version.line, version.description, version.status, version.version_date, "
            "         ROW_NUMBER() OVER (PARTITION BY root_map.root_id ORDER BY "
            "           CASE WHEN version.status = 1 THEN 0 ELSE 1 END, "
            "           version.version_date DESC NULLS LAST, version.created_at DESC, version.id) "
            "           AS version_rank "
            "  FROM root_map JOIN public.policy_types version "
            "    ON version.id = root_map.version_id "
            f"  WHERE version.deleted_at IS NULL AND {' AND '.join(predicates)}"
            ") SELECT id, root_id, type_name, api_code, line, description, status, version_date "
            "FROM ranked WHERE version_rank = 1 "
            "ORDER BY type_name ASC, version_date DESC NULLS LAST LIMIT :limit"
        )
        result = await self._session.execute(statement, params)
        return [
            PolicyTypeRecord(
                id=row["id"],
                root_id=row["root_id"],
                type_name=row["type_name"],
                api_code=row["api_code"],
                line=row["line"],
                description=row["description"],
                status=row["status"],
                version_date=(
                    row["version_date"].strftime("%m/%d/%Y") if row["version_date"] else None
                ),
            )
            for row in result.mappings().all()
        ]

    async def get_policy_type_details(
        self,
        *,
        policy_type_id: UUID,
        user_type: str,
        user_id: UUID,
    ) -> PolicyTypeDetails:
        """Read product coverages and intake questions while hiding internal-only fields."""
        company_only_filter = (
            ""
            if user_type in {SUPER_ADMIN, MANAGEMENT_STAFF}
            else ("AND COALESCE(is_company_used_only, FALSE) = FALSE")
        )
        ratings_result = await self._session.execute(
            text(
                "SELECT rating_name, rating_type FROM public.policy_type_ratings "
                "WHERE policy_type_id = :policy_type_id AND deleted_at IS NULL "
                "ORDER BY rating_type, rating_name LIMIT 100"
            ),
            {"policy_type_id": policy_type_id},
        )
        optionals_result = await self._session.execute(
            text(
                "SELECT name, description, type, main_type, operation_type "
                "FROM public.policy_type_optionals "
                "WHERE policy_type_id = :policy_type_id AND deleted_at IS NULL "
                f"{company_only_filter} ORDER BY main_type, name LIMIT 100"
            ),
            {"policy_type_id": policy_type_id},
        )
        questions_result = await self._session.execute(
            text(
                "SELECT question_text, description, question_actual_type, is_required, "
                "min_value, max_value, sequence_number "
                "FROM public.policy_type_questions "
                "WHERE policy_type_id = :policy_type_id AND deleted_at IS NULL "
                f"{company_only_filter} "
                "AND question_actual_type IN ('quote', 'both', 'pre_qualification', 'application') "
                "ORDER BY sequence_number NULLS LAST, question_text LIMIT 100"
            ),
            {"policy_type_id": policy_type_id},
        )
        forms_result = await self._session.execute(
            text(
                "WITH form_links AS ("
                "  SELECT link.form_id, 'Policy type' AS linked_from, "
                "         NULL::TEXT AS related_name, link.is_mandatory_form AS mandatory "
                "  FROM public.policy_type_forms link "
                "  WHERE link.policy_type_id = :policy_type_id AND link.deleted_at IS NULL "
                "  UNION ALL "
                "  SELECT link.form_id, 'Optional coverage' AS linked_from, optional.name, "
                "         NULL::BOOLEAN AS mandatory "
                "  FROM public.policy_type_optional_cl_forms link "
                "  JOIN public.policy_type_optionals optional "
                "    ON optional.id = link.optional_id AND optional.deleted_at IS NULL "
                "  WHERE optional.policy_type_id = :policy_type_id AND link.deleted_at IS NULL "
                "  UNION ALL "
                "  SELECT link.form_id, 'Rating' AS linked_from, rating.rating_name, "
                "         NULL::BOOLEAN AS mandatory "
                "  FROM public.policy_type_rating_forms link "
                "  JOIN public.policy_type_ratings rating "
                "    ON rating.id = link.rating_id AND rating.deleted_at IS NULL "
                "  WHERE rating.policy_type_id = :policy_type_id AND link.deleted_at IS NULL "
                ") SELECT DISTINCT form.form_code, form.form_type, form.description, "
                "form_links.linked_from, form_links.related_name, form_links.mandatory, "
                "latest.version_date "
                "FROM form_links JOIN public.policy_forms form "
                "  ON form.id = form_links.form_id AND form.deleted_at IS NULL "
                "LEFT JOIN LATERAL (SELECT version.version_date "
                "  FROM public.policy_forms_versions version "
                "  WHERE version.form_id = form.id AND version.deleted_at IS NULL "
                "  ORDER BY version.version_date DESC, version.created_at DESC LIMIT 1) latest "
                "  ON TRUE ORDER BY form.form_code, form_links.linked_from LIMIT 100"
            ),
            {"policy_type_id": policy_type_id},
        )
        if user_type == SUPER_ADMIN:
            template_filter = "template.status <> 4"
        else:
            template_filter = "template.status = 1"
        if user_type == SUPER_ADMIN:
            template_scope = "TRUE"
        elif user_type == AGENCY_USER:
            template_scope = (
                "(template.user_id = :user_id OR template.agency_id IN ("
                "SELECT staff.agency_id FROM public.agency_staffs staff "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL))"
            )
        elif user_type == POLICY_HOLDER:
            template_scope = "template.agency_id IS NULL AND template.type IN ('1', '2')"
        elif user_type == MANAGEMENT_STAFF:
            template_scope = (
                "template.type IN ('1', '2') AND "
                "(template.agency_id IS NULL OR template.user_id = :user_id)"
            )
        else:
            template_scope = "template.type IN ('1', '2')"
        templates_result = await self._session.execute(
            text(
                "SELECT template.name, template.status, agency.name AS agency_name "
                "FROM public.policy_templates template "
                "LEFT JOIN public.agencies agency ON agency.id = template.agency_id "
                " AND agency.deleted_at IS NULL "
                "WHERE template.policy_type_id = :policy_type_id "
                "AND template.deleted_at IS NULL "
                f"AND {template_filter} AND {template_scope} "
                "ORDER BY template.name, agency.name LIMIT 50"
            ),
            {"policy_type_id": policy_type_id, "user_id": user_id},
        )
        template_questions_result = await self._session.execute(
            text(
                "SELECT template.name AS template_name, question.question_text, "
                "question.question_actual_type, question.is_required "
                "FROM public.policy_templates template "
                "JOIN public.policy_template_question_answers assigned "
                " ON assigned.policy_template_id = template.id "
                " AND assigned.deleted_at IS NULL "
                "JOIN public.policy_type_questions question "
                " ON question.id = assigned.question_id AND question.deleted_at IS NULL "
                "WHERE template.policy_type_id = :policy_type_id "
                "AND template.deleted_at IS NULL "
                f"AND {template_filter} AND {template_scope} "
                "AND (:can_see_company_only OR "
                "COALESCE(question.is_company_used_only, FALSE) = FALSE) "
                "ORDER BY template.name, question.sequence_number NULLS LAST, "
                "question.question_text LIMIT 500"
            ),
            {
                "policy_type_id": policy_type_id,
                "user_id": user_id,
                "can_see_company_only": user_type in {SUPER_ADMIN, MANAGEMENT_STAFF},
            },
        )
        agency_result = await self._session.execute(
            text(
                "SELECT DISTINCT a.name FROM public.policy_type_agencies pta "
                "JOIN public.agencies a ON a.id = pta.agency_id AND a.deleted_at IS NULL "
                "WHERE pta.deleted_at IS NULL AND pta.status = 1 "
                "AND pta.policy_type_id IN ("
                "  WITH RECURSIVE parents(id, parent_id) AS ("
                "    SELECT id, parent_id FROM public.policy_types WHERE id = :policy_type_id "
                "    UNION ALL SELECT p.id, p.parent_id FROM public.policy_types p "
                "      JOIN parents ON p.id = parents.parent_id WHERE p.deleted_at IS NULL"
                "  ) SELECT id FROM parents"
                ") AND (CAST(:is_admin AS BOOLEAN) OR pta.agency_id IN ("
                "  SELECT staff.agency_id FROM public.agency_staffs staff "
                "  WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL"
                "  UNION SELECT staff.agency_id FROM public.agency_staffs staff "
                "  JOIN public.agency_policyholders aph ON aph.staff_id = staff.id "
                "  WHERE aph.user_id = :user_id AND aph.deleted_at IS NULL "
                "    AND staff.deleted_at IS NULL"
                ")) ORDER BY a.name LIMIT 50"
            ),
            {
                "policy_type_id": policy_type_id,
                "is_admin": user_type == SUPER_ADMIN,
                "user_id": user_id,
            },
        )
        return PolicyTypeDetails(
            ratings=[dict(row) for row in ratings_result.mappings().all()],
            optionals=[dict(row) for row in optionals_result.mappings().all()],
            questions=[dict(row) for row in questions_result.mappings().all()],
            forms=[dict(row) for row in forms_result.mappings().all()],
            templates=[dict(row) for row in templates_result.mappings().all()],
            template_questions=[dict(row) for row in template_questions_result.mappings().all()],
            agency_names=[row["name"] for row in agency_result.mappings().all()],
        )

    async def find_quotes(
        self,
        *,
        user_id: UUID,
        user_type: str,
        search: str | None = None,
        quote_id: UUID | None = None,
        year: int | None = None,
        limit: int = 10,
    ) -> list[QuoteRecord]:
        """Return non-archived quotes only within the caller's access scope."""
        params: dict[str, object] = {
            "user_id": user_id,
            "limit": max(1, min(limit, 50)),
        }
        if user_type == SUPER_ADMIN:
            scope = "TRUE"
        elif user_type == MANAGEMENT_STAFF:
            scope = (
                "(q.created_user_id = :user_id OR q.policy_holder_id IN ("
                "SELECT aph.user_id FROM public.agency_policyholders aph "
                "JOIN public.agency_staffs staff ON staff.id = aph.staff_id "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL "
                "AND aph.deleted_at IS NULL))"
            )
        elif user_type == AGENCY_USER:
            scope = (
                "(q.agent_id IN (SELECT staff.id FROM public.agency_staffs staff "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL) OR "
                "q.agency_id IN (SELECT staff.agency_id FROM public.agency_staffs staff "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL))"
            )
        elif user_type == POLICY_HOLDER:
            scope = "q.policy_holder_id = :user_id"
        else:
            return []
        filters = [scope, "q.deleted_at IS NULL", "q.status <> 10"]
        if quote_id is not None:
            filters.append("q.id = :quote_id")
            params["quote_id"] = quote_id
        elif search:
            filters.append(
                "(q.quote_code ILIKE :search OR holder.name ILIKE :search "
                "OR concat_ws(' ', holder.first_name, holder.last_name) ILIKE :search "
                "OR product.type_name ILIKE :search)"
            )
            params["search"] = f"%{search.strip()}%"
        if year is not None and 1900 <= year <= 2200:
            filters.append("EXTRACT(YEAR FROM COALESCE(q.effective_date, q.created_at)) = :year")
            params["year"] = year

        result = await self._session.execute(
            text(
                "SELECT q.id, q.quote_code, q.policy_type_id, product.type_name "
                "AS policy_type_name, q.policy_holder_id, COALESCE(holder.name, "
                "concat_ws(' ', holder.first_name, holder.last_name)) AS policy_holder_name, "
                "q.status, q.premium, q.total_coverage, q.valid_until, q.created_at, "
                "q.effective_date, q.expiry_date "
                "FROM public.quotes q "
                "LEFT JOIN public.policy_types product ON product.id = q.policy_type_id "
                "LEFT JOIN public.users holder ON holder.id = q.policy_holder_id "
                f"WHERE {' AND '.join(filters)} "
                "ORDER BY q.created_at DESC NULLS LAST, q.id DESC LIMIT :limit"
            ),
            params,
        )
        return [
            QuoteRecord(
                id=row["id"],
                quote_code=row["quote_code"],
                policy_type_id=row["policy_type_id"],
                policy_type_name=row["policy_type_name"],
                policy_holder_id=row["policy_holder_id"],
                policy_holder_name=row["policy_holder_name"],
                status=row["status"],
                premium=row["premium"],
                total_coverage=row["total_coverage"],
                valid_until=(
                    row["valid_until"].strftime("%m/%d/%Y") if row["valid_until"] else None
                ),
                created_at=(row["created_at"].strftime("%m/%d/%Y") if row["created_at"] else None),
                effective_date=(
                    row["effective_date"].strftime("%m/%d/%Y") if row["effective_date"] else None
                ),
                expiry_date=(
                    row["expiry_date"].strftime("%m/%d/%Y") if row["expiry_date"] else None
                ),
            )
            for row in result.mappings().all()
        ]

    async def calculate_quote_snapshot(
        self,
        *,
        quote: QuoteRecord,
        user_id: UUID,
        user_type: str,
    ) -> QuoteCalculation:
        """Recompute a saved quote's totals using INVX's read-only price snapshots."""
        scope = self._quote_scope(user_id, user_type)
        if scope is None:
            return QuoteCalculation(Decimal(0), Decimal(0), 0, 0)
        params: dict[str, object] = {"quote_id": quote.id, "user_id": user_id}
        properties = await self._session.execute(
            text(
                "SELECT property.id FROM public.quote_properties property "
                "JOIN public.quotes q ON q.id = property.quote_id "
                f"WHERE q.id = :quote_id AND {scope} "
                "AND q.deleted_at IS NULL AND property.deleted_at IS NULL"
            ),
            params,
        )
        property_ids = [row["id"] for row in properties.mappings().all()]
        if not property_ids:
            return QuoteCalculation(Decimal(0), Decimal(0), 0, 0)

        ratings = await self._session.execute(
            text(
                "SELECT property.id AS property_id, rating.premium, rating.limit "
                "FROM public.quote_properties property "
                "JOIN public.quotes q ON q.id = property.quote_id "
                "JOIN public.quote_properties_ratings rating "
                "  ON rating.property_id = property.id AND rating.deleted_at IS NULL "
                f"WHERE q.id = :quote_id AND {scope} "
                "AND q.deleted_at IS NULL AND property.deleted_at IS NULL"
            ),
            params,
        )
        optionals = await self._session.execute(
            text(
                "SELECT property.id AS property_id, optional.premium, "
                "optional.another_premium, optional.limit, optional.type, "
                "configuration.operation_type "
                "FROM public.quote_properties property "
                "JOIN public.quotes q ON q.id = property.quote_id "
                "JOIN public.quote_properties_optionals optional "
                "  ON optional.property_id = property.id AND optional.deleted_at IS NULL "
                "JOIN public.policy_type_optionals configuration "
                "  ON configuration.id = optional.pt_optional_id "
                f"WHERE q.id = :quote_id AND {scope} "
                "AND q.deleted_at IS NULL AND property.deleted_at IS NULL "
                "AND lower(configuration.name) NOT LIKE '%inland flood%'"
            ),
            params,
        )
        policy_wides = await self._session.execute(
            text(
                "SELECT wide.premium, wide.limit, configuration.operation_type "
                "FROM public.quote_policy_wides wide "
                "JOIN public.quotes q ON q.id = wide.quote_id "
                "JOIN public.policy_type_optionals configuration "
                "  ON configuration.id = wide.pt_optional_id "
                f"WHERE q.id = :quote_id AND {scope} "
                "AND q.deleted_at IS NULL AND wide.deleted_at IS NULL"
            ),
            params,
        )

        zero = Decimal("0")
        property_totals: dict[UUID, dict[str, Any]] = {
            property_id: {
                "rating_premium": zero,
                "rating_limit": zero,
                "optional_premium": zero,
                "optional_limit": zero,
                "rating_count": 0,
                "optional_count": 0,
            }
            for property_id in property_ids
        }
        component_count = 0
        for row in ratings.mappings().all():
            total = property_totals[row["property_id"]]
            total["rating_premium"] += self._decimal(row["premium"])
            total["rating_limit"] += self._decimal(row["limit"])
            total["rating_count"] += 1
            component_count += 1
        for row in optionals.mappings().all():
            total = property_totals[row["property_id"]]
            sign = -1 if row["operation_type"] == "SUBTRACTION" else 1
            total["optional_premium"] += sign * (
                self._decimal(row["premium"]) + self._decimal(row["another_premium"])
            )
            # INVX excludes liability limits in the combined rating/optional roll-up.
            # Its optionals-only path includes those limits, matching the application logic.
            if total["rating_count"] == 0 or row["type"] != "LIABILITIES":
                total["optional_limit"] += sign * self._decimal(row["limit"])
            total["optional_count"] += 1
            component_count += 1

        premium_total = zero
        coverage_total = zero
        for total in property_totals.values():
            # INVX rounds each property's combined rating and optional premium
            # before adding policy-wide components, then rounds the quote total.
            property_premium = total["rating_premium"] + total["optional_premium"]
            premium_total += property_premium.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
            coverage_total += total["rating_limit"] + total["optional_limit"]

        for row in policy_wides.mappings().all():
            sign = -1 if row["operation_type"] == "SUBTRACTION" else 1
            premium_total += sign * self._decimal(row["premium"])
            coverage_total += sign * self._decimal(row["limit"])
            component_count += 1

        rounded_premium = premium_total.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        return QuoteCalculation(
            premium=rounded_premium,
            coverage_limit=coverage_total,
            property_count=len(property_ids),
            component_count=component_count,
        )

    @staticmethod
    def _decimal(value: object) -> Decimal:
        if value is None:
            return Decimal("0")
        try:
            return Decimal(str(value))
        except Exception:
            return Decimal("0")

    @staticmethod
    def _quote_scope(user_id: UUID, user_type: str) -> str | None:
        if user_type == SUPER_ADMIN:
            return "TRUE"
        if user_type == MANAGEMENT_STAFF:
            return (
                "(q.created_user_id = :user_id OR q.policy_holder_id IN ("
                "SELECT aph.user_id FROM public.agency_policyholders aph "
                "JOIN public.agency_staffs staff ON staff.id = aph.staff_id "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL "
                "AND aph.deleted_at IS NULL))"
            )
        if user_type == AGENCY_USER:
            return (
                "(q.agent_id IN (SELECT staff.id FROM public.agency_staffs staff "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL) OR "
                "q.agency_id IN (SELECT staff.agency_id FROM public.agency_staffs staff "
                "WHERE staff.user_id = :user_id AND staff.deleted_at IS NULL))"
            )
        if user_type == POLICY_HOLDER:
            return "q.policy_holder_id = :user_id"
        return None
