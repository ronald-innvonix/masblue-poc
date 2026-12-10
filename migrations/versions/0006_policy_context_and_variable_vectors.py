"""Persist policy conversation context and allow model-specific vector dimensions."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0006_policy_context_vectors"
down_revision: str | None = "0005_message_model"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add conversation policy context and widen stored embeddings to untyped vectors."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_index("idx_document_chunk_hnsw", table_name="document_chunk", schema=schema)
    op.alter_column(
        "document_chunk",
        "embedding",
        existing_type=Vector(1536),
        type_=Vector(),
        existing_nullable=False,
        schema=schema,
        postgresql_using="embedding::vector",
    )
    op.add_column(
        "conversations",
        sa.Column(
            "policy_context",
            postgresql.JSONB(),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        schema=schema,
    )


def downgrade() -> None:
    """Restore 1536-dimensional vectors; downgrade fails if another dimension was stored."""
    schema = op.get_context().config.attributes["db_schema"]
    op.drop_column("conversations", "policy_context", schema=schema)
    op.alter_column(
        "document_chunk",
        "embedding",
        existing_type=Vector(),
        type_=Vector(1536),
        existing_nullable=False,
        schema=schema,
        postgresql_using="embedding::vector(1536)",
    )
    op.create_index(
        "idx_document_chunk_hnsw",
        "document_chunk",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
        schema=schema,
    )
