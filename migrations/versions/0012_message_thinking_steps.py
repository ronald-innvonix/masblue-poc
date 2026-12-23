"""Persist user-facing assistant progress steps with messages."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0012_message_thinking_steps"
down_revision: str | None = "0011_classification_token_usage"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add a non-null JSON list of progress steps to each chat message."""
    schema = op.get_context().config.attributes["db_schema"]
    op.add_column(
        "messages",
        sa.Column(
            "thinking_steps",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        schema=schema,
    )


def downgrade() -> None:
    """Remove persisted assistant progress steps."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_column("messages", "thinking_steps", schema=schema)
