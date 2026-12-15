"""Track when each manual document was first created."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010_manual_document_created_at"
down_revision: str | None = "0009_stable_conversation_user_id"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add a creation timestamp and backfill existing manuals from their update time."""
    schema = op.get_context().config.attributes["db_schema"]
    op.add_column(
        "manual_document",
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        schema=schema,
    )
    op.execute(
        sa.text(
            f'UPDATE "{schema}".manual_document '
            "SET created_at = updated_at WHERE created_at IS NULL"
        )
    )
    op.alter_column(
        "manual_document",
        "created_at",
        existing_type=sa.DateTime(timezone=True),
        server_default=sa.text("now()"),
        nullable=False,
        schema=schema,
    )


def downgrade() -> None:
    """Remove the manual creation timestamp."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_column("manual_document", "created_at", schema=schema)
