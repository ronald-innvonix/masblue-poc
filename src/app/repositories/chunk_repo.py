"""Persist document vectors and perform tenant-scoped hybrid retrieval."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document_chunk import DocumentChunk


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Carry retrieved text and citation metadata across service layers."""

    chunk_id: UUID
    source_type: str
    source_id: UUID
    chunk_text: str
    section_ref: str | None
    page_number: int | None
    metadata: dict[str, Any]
    semantic_similarity: float | None = None
    keyword_match: bool = False


class ChunkRepository:
    """Encapsulate vector chunk storage and SQL-filtered retrieval."""

    def __init__(self, session: AsyncSession) -> None:
        """Store the request-scoped asynchronous database session."""
        self._session = session

    @staticmethod
    def hnsw_index_statement(
        *,
        schema: str,
        embedding_model_id: UUID,
        dimensions: int,
        distance_metric: str = "cosine",
    ) -> str | None:
        """Build an identifier-safe partial HNSW index for one model dimension."""
        if not schema.replace("_", "").isalnum() or dimensions < 1 or dimensions > 16_000:
            raise ValueError("Invalid schema or embedding dimensions")
        operator_classes = {
            "cosine": "cosine",
            "euclidean": "l2",
            "inner_product": "ip",
        }
        operator_class_suffix = operator_classes.get(distance_metric)
        if operator_class_suffix is None:
            raise ValueError("Unsupported embedding distance metric")
        if dimensions > 4000:
            return None
        vector_type = "halfvec" if dimensions > 2000 else "vector"
        operator_class = f"{vector_type}_{operator_class_suffix}_ops"
        index_name = f"idx_doc_chunk_hnsw_{embedding_model_id.hex}"
        return (
            f'CREATE INDEX IF NOT EXISTS "{index_name}" ON "{schema}"."document_chunk" '
            f"USING hnsw ((embedding::{vector_type}({dimensions})) {operator_class}) "
            f"WITH (m = 16, ef_construction = 64) "
            f"WHERE embedding_model_id = '{embedding_model_id}'::uuid"
        )

    async def replace_source(
        self,
        *,
        source_type: str,
        source_id: UUID,
        embedding_model_id: UUID,
        tenant_id: UUID | None,
        policy_id: UUID | None,
        chunks: Sequence[tuple[str, int | None, str | None, dict[str, Any], int]],
        vectors: Sequence[list[float]],
    ) -> None:
        """Replace all chunks for one source and embedding model atomically."""
        await self._session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.source_type == source_type,
                DocumentChunk.source_id == source_id,
                DocumentChunk.embedding_model_id == embedding_model_id,
            )
        )
        self._session.add_all(
            [
                DocumentChunk(
                    source_type=source_type,
                    source_id=source_id,
                    embedding_model_id=embedding_model_id,
                    tenant_id=tenant_id,
                    policy_id=policy_id,
                    chunk_text=chunk[0],
                    page_number=chunk[1],
                    section_ref=chunk[2],
                    chunk_metadata=chunk[3],
                    token_count=chunk[4],
                    embedding=vector,
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
        )
        await self._session.flush()

    async def count_source(
        self,
        *,
        source_type: str,
        source_id: UUID,
        embedding_model_id: UUID,
    ) -> int:
        """Count vectors already committed for a source and embedding model."""
        result = await self._session.execute(
            select(func.count())
            .select_from(DocumentChunk)
            .where(
                DocumentChunk.source_type == source_type,
                DocumentChunk.source_id == source_id,
                DocumentChunk.embedding_model_id == embedding_model_id,
            )
        )
        return int(result.scalar_one())

    async def list_source_text(
        self,
        *,
        source_type: str,
        source_id: UUID,
        embedding_model_id: UUID,
    ) -> list[tuple[str, int | None, str | None, dict[str, Any], int]]:
        """Read chunk text from a completed model when rebuilding a PDF index."""
        result = await self._session.execute(
            select(
                DocumentChunk.chunk_text,
                DocumentChunk.page_number,
                DocumentChunk.section_ref,
                DocumentChunk.chunk_metadata,
                DocumentChunk.token_count,
            )
            .where(
                DocumentChunk.source_type == source_type,
                DocumentChunk.source_id == source_id,
                DocumentChunk.embedding_model_id == embedding_model_id,
            )
            .order_by(
                DocumentChunk.page_number,
                DocumentChunk.created_at,
                DocumentChunk.id,
            )
        )
        return [
            (
                str(row.chunk_text),
                row.page_number,
                row.section_ref,
                dict(row.chunk_metadata or {}),
                int(row.token_count or 0),
            )
            for row in result
        ]

    async def delete_source(
        self,
        *,
        source_type: str,
        source_id: UUID,
        embedding_model_id: UUID,
    ) -> None:
        """Delete vectors for a source before indexing changed source content."""
        await self._session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.source_type == source_type,
                DocumentChunk.source_id == source_id,
                DocumentChunk.embedding_model_id == embedding_model_id,
            )
        )

    async def append_source(
        self,
        *,
        source_type: str,
        source_id: UUID,
        embedding_model_id: UUID,
        tenant_id: UUID | None,
        policy_id: UUID | None,
        chunks: Sequence[tuple[str, int | None, str | None, dict[str, Any], int]],
        vectors: Sequence[list[float]],
    ) -> None:
        """Append one successfully embedded batch without replacing prior batches."""
        self._session.add_all(
            [
                DocumentChunk(
                    source_type=source_type,
                    source_id=source_id,
                    embedding_model_id=embedding_model_id,
                    tenant_id=tenant_id,
                    policy_id=policy_id,
                    chunk_text=chunk[0],
                    page_number=chunk[1],
                    section_ref=chunk[2],
                    chunk_metadata=chunk[3],
                    token_count=chunk[4],
                    embedding=vector,
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
        )
        await self._session.flush()

    async def search(
        self,
        *,
        embedding: list[float],
        dimensions: int,
        embedding_model_id: UUID,
        tenant_id: UUID | None,
        policy_id: UUID | None,
        source_id: UUID | None = None,
        source_ids: Sequence[UUID] | None = None,
        query: str,
        limit: int = 8,
        distance_metric: str = "cosine",
    ) -> list[RetrievedChunk]:
        """Return vector and keyword candidates restricted to the selected tenant."""
        if type(dimensions) is not int or not 1 <= dimensions <= 16_000:
            raise ValueError("Invalid embedding dimensions")
        if type(limit) is not int or limit < 1:
            raise ValueError("Retrieval limit must be a positive integer")
        limit = min(limit, 8)
        if source_ids is not None and not source_ids:
            return []
        distance_operators = {
            "cosine": "<=>",
            "euclidean": "<->",
            "inner_product": "<#>",
        }
        distance_operator = distance_operators.get(distance_metric)
        if distance_operator is None:
            raise ValueError("Unsupported embedding distance metric")
        vector_type = "halfvec" if dimensions > 2000 else "vector"
        vector_expression = f"embedding::{vector_type}({dimensions})"
        tenant_predicate = "tenant_id IS NULL" if tenant_id is None else "tenant_id = :tenant_id"
        base_predicate = f"embedding_model_id = :embedding_model_id AND {tenant_predicate}"
        if policy_id is not None:
            base_predicate += " AND policy_id = :policy_id AND source_type = 'policy_document'"
            if source_id is not None:
                base_predicate += " AND source_id = :source_id"
            if source_ids is not None:
                base_predicate += " AND source_id IN :source_ids"
        else:
            base_predicate += " AND source_type = 'manual_document'"

        vector_statement = text(
            f"""SELECT id, source_type, source_id, chunk_text, section_ref, page_number,
                metadata, {vector_expression} {distance_operator}
                CAST(:embedding AS {vector_type}({dimensions}))
                AS distance FROM document_chunk WHERE {base_predicate}
                ORDER BY distance ASC LIMIT :limit"""
        ).bindparams(bindparam("embedding", type_=Vector()))
        if source_ids is not None:
            vector_statement = vector_statement.bindparams(
                bindparam("source_ids", expanding=True)
            )
        params: dict[str, Any] = {
            "embedding": embedding,
            "embedding_model_id": embedding_model_id,
            "tenant_id": tenant_id,
            "limit": limit,
        }
        if policy_id is not None:
            params["policy_id"] = policy_id
            if source_id is not None:
                params["source_id"] = source_id
            if source_ids is not None:
                params["source_ids"] = list(source_ids)
        vector_result = await self._session.execute(vector_statement, params)

        keyword_statement = text(
            """SELECT id, source_type, source_id, chunk_text, section_ref, page_number,
                metadata, ts_rank_cd(to_tsvector('english', chunk_text),
                websearch_to_tsquery('english', :query)) AS rank FROM document_chunk
                WHERE """
            + base_predicate
            + " AND to_tsvector('english', chunk_text) @@ "
            "websearch_to_tsquery('english', :query) ORDER BY rank DESC LIMIT :limit"
        )
        if source_ids is not None:
            keyword_statement = keyword_statement.bindparams(
                bindparam("source_ids", expanding=True)
            )
        keyword_result = await self._session.execute(
            keyword_statement,
            {**params, "query": query},
        )

        ranked: dict[UUID, tuple[float, Any, float | None, bool]] = {}
        for source_index, result_rows in enumerate(
            (vector_result.mappings().all(), keyword_result.mappings().all())
        ):
            for rank, row in enumerate(result_rows, start=1):
                chunk_id = row["id"]
                score, prior_row, similarity, keyword_match = ranked.get(
                    chunk_id,
                    (0.0, row, None, False),
                )
                if source_index == 0:
                    distance = float(row["distance"])
                    if distance_metric == "cosine":
                        similarity = 1.0 - distance
                    elif distance_metric == "euclidean":
                        similarity = 1.0 / (1.0 + max(distance, 0.0))
                    else:
                        score = max(-60.0, min(60.0, -distance))
                        similarity = 1.0 / (1.0 + exp(-score))
                else:
                    keyword_match = True
                ranked[chunk_id] = (
                    score + 1.0 / (60 + rank),
                    prior_row,
                    similarity,
                    keyword_match,
                )
        ordered = sorted(ranked.values(), key=lambda item: item[0], reverse=True)[:limit]
        return [
            RetrievedChunk(
                chunk_id=row["id"],
                source_type=row["source_type"],
                source_id=row["source_id"],
                chunk_text=row["chunk_text"],
                section_ref=row["section_ref"],
                page_number=row["page_number"],
                metadata=dict(row["metadata"] or {}),
                semantic_similarity=similarity,
                keyword_match=keyword_match,
            )
            for _, row, similarity, keyword_match in ordered
        ]
