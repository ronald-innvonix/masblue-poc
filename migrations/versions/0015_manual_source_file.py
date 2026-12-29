"""Retain uploaded PDF source files for authenticated citation links."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015_manual_source_file"
down_revision: str | None = "0014_message_suggestions"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Store the original PDF bytes so citation links can open at the cited page."""
    schema = op.get_context().config.attributes["db_schema"]
    op.add_column(
        "manual_document",
        sa.Column("source_file", sa.LargeBinary(), nullable=True),
        schema=schema,
    )


def downgrade() -> None:
    """Remove retained source files."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_column("manual_document", "source_file", schema=schema)
