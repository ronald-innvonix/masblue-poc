"""Manual document ORM model for Feature 1 help knowledge base."""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Integer, LargeBinary, String, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, UUIDPrimaryKey


class ManualDocument(UUIDPrimaryKey, Base):
    """Structured user manual module indexed for onboarding and system help."""

    __tablename__ = "manual_document"

    flow_key: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    product_type: Mapped[str] = mapped_column(String(50), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    module_content: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    source_file: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    version: Mapped[str] = mapped_column(
        String(20),
        server_default=text("'1.0'"),
        default="1.0",
        nullable=False,
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20),
        server_default=text("'published'"),
        default="published",
        nullable=False,
    )
    token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
