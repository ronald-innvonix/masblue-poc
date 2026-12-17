"""Read-only mappings for policy data owned by the management backend."""

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import Boolean, DateTime, Numeric, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class PublicUser(Base):
    """Expose identity and role columns from the public users table."""

    __tablename__ = "users"
    __table_args__ = {"schema": "public"}

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    name: Mapped[str | None] = mapped_column(String)
    first_name: Mapped[str | None] = mapped_column(String)
    last_name: Mapped[str | None] = mapped_column(String)
    type: Mapped[str] = mapped_column(String(10), nullable=False)
    is_active: Mapped[str] = mapped_column(String(10), nullable=False)
    is_block: Mapped[str] = mapped_column(String(10), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PublicPolicy(Base):
    """Expose policy ownership and assignment columns from public policies."""

    __tablename__ = "policies"
    __table_args__ = {"schema": "public"}

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    policy_code: Mapped[str] = mapped_column(String, nullable=False)
    total_premium: Mapped[Decimal | None] = mapped_column(Numeric(20, 2))
    effective_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expiry_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String, nullable=False)
    current_policy_status: Mapped[str | None] = mapped_column(String)
    policy_holder_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    agent_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PublicPolicyRevision(Base):
    """Expose revision identity and ordering columns from public policy revisions."""

    __tablename__ = "policy_revisions"
    __table_args__ = {"schema": "public"}

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    policy_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    policy_term_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    quote_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    revision_label: Mapped[str | None] = mapped_column(String)
    end_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    policy_payment: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PublicPolicyTerm(Base):
    """Expose the term dates attached to one policy revision."""

    __tablename__ = "policy_terms"
    __table_args__ = {"schema": "public"}

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    effective_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expiration_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PublicPolicyDocument(Base):
    """Expose declaration lookup columns from public policy documents."""

    __tablename__ = "policy_documents"
    __table_args__ = {"schema": "public"}

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    policy_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    policy_revision_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    type: Mapped[str] = mapped_column(String, nullable=False)
    file_path: Mapped[str | None] = mapped_column(String)
    is_visible_for_policyholder: Mapped[bool] = mapped_column(Boolean, nullable=False)
    doc_code: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PublicAgencyStaff(Base):
    """Expose agent-to-user identity mapping from public agency staffs."""

    __tablename__ = "agency_staffs"
    __table_args__ = {"schema": "public"}

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PublicAgencyPolicyholder(Base):
    """Expose staff-to-buyer associations from public agency policyholders."""

    __tablename__ = "agency_policyholders"
    __table_args__ = {"schema": "public"}

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    staff_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
