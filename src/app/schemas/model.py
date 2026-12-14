"""Validated API contracts for chat and embedding model configuration."""

from typing import Literal
from uuid import UUID

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, SecretStr, field_validator

ModelProvider = Literal["openai", "gemini"]
ModelType = Literal["embedding", "conversation"]
DistanceMetric = Literal["cosine", "euclidean", "inner_product"]


def _clean_required_string(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


class ModelCreateRequest(BaseModel):
    """Fields required to create an inactive model configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: ModelProvider
    type: ModelType
    model: str = Field(min_length=1, max_length=100)
    dimensions: int | None = Field(default=None, ge=1, le=4000)
    distance_metric: DistanceMetric
    api_key: SecretStr = Field(min_length=1, max_length=512)
    base_url: AnyHttpUrl | None = Field(default=None, max_length=2048)

    @field_validator("model")
    @classmethod
    def model_must_not_be_blank(cls, value: str) -> str:
        return _clean_required_string(value, "model")

    @field_validator("distance_metric")
    @classmethod
    def distance_metric_must_be_supported(cls, value: str) -> str:
        return _clean_required_string(value, "distance_metric")

    @field_validator("api_key")
    @classmethod
    def api_key_must_not_be_blank(cls, value: SecretStr) -> SecretStr:
        cleaned = _clean_required_string(value.get_secret_value(), "api_key")
        return SecretStr(cleaned)

    @field_validator("base_url", mode="before")
    @classmethod
    def blank_base_url_becomes_unset(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("base_url")
    @classmethod
    def base_url_must_not_contain_secrets(cls, value: AnyHttpUrl | None) -> AnyHttpUrl | None:
        if value is not None and (
            value.username or value.password or value.query or value.fragment
        ):
            raise ValueError(
                "base_url must not include credentials, query parameters, or fragments"
            )
        return value


class ModelUpdateRequest(BaseModel):
    """Update the optional provider endpoint without changing model credentials."""

    model_config = ConfigDict(extra="forbid")

    base_url: AnyHttpUrl | None = Field(max_length=2048)

    @field_validator("base_url", mode="before")
    @classmethod
    def blank_base_url_becomes_unset(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("base_url")
    @classmethod
    def base_url_must_not_contain_secrets(cls, value: AnyHttpUrl | None) -> AnyHttpUrl | None:
        if value is not None and (
            value.username or value.password or value.query or value.fragment
        ):
            raise ValueError(
                "base_url must not include credentials, query parameters, or fragments"
            )
        return value


class ChatModelResponse(BaseModel):
    """Public model record shape; the API key is always masked."""

    id: UUID
    provider: str | None
    type: str | None
    model: str | None
    dimensions: int | None
    distance_metric: str | None
    api_key: str | None
    api_key_configured: bool
    base_url: str | None
    is_active: bool


class ChatModelListResponse(BaseModel):
    """Paginated list of model configurations."""

    items: list[ChatModelResponse]
    page: int
    page_size: int
    total: int
