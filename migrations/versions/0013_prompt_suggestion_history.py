"""Store recently shown prompt IDs to rotate new-chat suggestions."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0013_prompt_suggestion_history"
down_revision: str | None = "0012_message_thinking_steps"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create one bounded suggestion history row per verified account."""
    schema = op.get_context().config.attributes["db_schema"]
    op.create_table(
        "chat_prompt_suggestion_history",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column(
            "recent_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("user_id", name="pk_chat_prompt_suggestion_history"),
        schema=schema,
    )


def downgrade() -> None:
    """Remove stored prompt rotation history."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_table("chat_prompt_suggestion_history", schema=schema)
