"""Persist provider-reported chat input and output token usage."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008_message_token_usage"
down_revision: str | None = "0007_vector_retention"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable usage counters to assistant messages."""
    schema = op.get_context().config.attributes["db_schema"]
    op.add_column(
        "messages",
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        schema=schema,
    )
    op.add_column(
        "messages",
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        schema=schema,
    )


def downgrade() -> None:
    """Remove provider usage counters from messages."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_column("messages", "output_tokens", schema=schema)
    op.drop_column("messages", "input_tokens", schema=schema)
