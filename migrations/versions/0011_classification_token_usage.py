"""Persist intent classifier token usage separately from answer generation."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011_classification_token_usage"
down_revision: str | None = "0010_manual_document_created_at"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable input and output counters for intent classification calls."""
    schema = op.get_context().config.attributes["db_schema"]
    op.add_column(
        "messages",
        sa.Column("classification_input_tokens", sa.Integer(), nullable=True),
        schema=schema,
    )
    op.add_column(
        "messages",
        sa.Column("classification_output_tokens", sa.Integer(), nullable=True),
        schema=schema,
    )


def downgrade() -> None:
    """Remove intent classifier token counters."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_column("messages", "classification_output_tokens", schema=schema)
    op.drop_column("messages", "classification_input_tokens", schema=schema)
