"""Persist generated follow-up suggestions with assistant messages."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0014_message_suggestions"
down_revision: str | None = "0013_prompt_suggestion_history"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add an empty-by-default JSONB array of next-question button labels."""
    schema = op.get_context().config.attributes["db_schema"]
    op.add_column(
        "messages",
        sa.Column(
            "suggestions",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        schema=schema,
    )


def downgrade() -> None:
    """Drop persisted message suggestions."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_column("messages", "suggestions", schema=schema)
