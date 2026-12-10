"""Track vectorization progress for stale partial-index cleanup."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_vector_retention"
down_revision: str | None = "0006_policy_context_vectors"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add a progress timestamp and lookup index for retention maintenance."""
    schema = op.get_context().config.attributes["db_schema"]
    op.add_column(
        "document_vector_status",
        sa.Column(
            "last_progress_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        schema=schema,
    )
    op.create_index(
        "idx_document_vector_status_retention",
        "document_vector_status",
        ["source_type", "status", "last_progress_at"],
        unique=False,
        schema=schema,
    )
    op.create_index(
        "idx_document_chunk_source_model",
        "document_chunk",
        ["source_type", "source_id", "embedding_model_id"],
        unique=False,
        schema=schema,
    )


def downgrade() -> None:
    """Remove the vectorization retention metadata."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_index(
        "idx_document_vector_status_retention",
        table_name="document_vector_status",
        schema=schema,
    )
    op.drop_index(
        "idx_document_chunk_source_model",
        table_name="document_chunk",
        schema=schema,
    )
    op.drop_column("document_vector_status", "last_progress_at", schema=schema)
