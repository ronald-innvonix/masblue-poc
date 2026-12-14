"""Request and response models for super-admin manual ingestion."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ManualIngestRequest(BaseModel):
    """Describe one structured help-manual module for ingestion."""

    model_config = ConfigDict(extra="forbid")

    flow_key: str = Field(min_length=1, max_length=100)
    product_type: str = Field(min_length=1, max_length=50)
    title: str = Field(min_length=1, max_length=255)
    module_content: dict[str, Any] = Field(min_length=1)
    version: str = Field(default="1.0", max_length=20)

    @field_validator("flow_key", "product_type", "title", "version")
    @classmethod
    def text_fields_must_not_be_blank(cls, value: str) -> str:
        """Reject blank-only manual metadata while preserving submitted text."""
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class ManualIngestResponse(BaseModel):
    """Report the queued manual document and vectorization status."""

    document_id: UUID
    status: str
