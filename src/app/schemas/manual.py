"""Request and response models for super-admin manual ingestion."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class ManualIngestRequest(BaseModel):
    """Describe one structured help-manual module for ingestion."""

    flow_key: str = Field(min_length=1, max_length=100)
    product_type: str = Field(min_length=1, max_length=50)
    title: str = Field(min_length=1, max_length=255)
    module_content: dict[str, Any]
    version: str = Field(default="1.0", max_length=20)


class ManualIngestResponse(BaseModel):
    """Report the queued manual document and vectorization status."""

    document_id: UUID
    status: str
