"""Environment-backed application settings."""

from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    """Validated runtime configuration loaded from environment variables."""

    app_env: str = "development"
    log_level: str = "INFO"
    db_host: str = "localhost"
    db_port: int = Field(default=5432, gt=0, le=65535)
    db_name: str = "ai_chat"
    db_username: str | None = None
    db_password: str | None = None
    db_schema: str = Field(default="ai_chat", pattern=r"^[a-z][a-z0-9_]{0,62}$")
    storage_base_url: str = ""
    jwt_secret: str | None = None
    jwt_public_key: str | None = None
    jwt_algorithm: str = "HS256"
    aes_secret_key: str | None = None
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    llm_provider: str = "stub"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "stub"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int | None = Field(default=None, gt=0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    chat_max_input_tokens: int = Field(default=12_000, gt=0)
    chat_max_output_tokens: int = Field(default=2_048, ge=64)
    intent_llm_provider: str | None = None
    intent_llm_base_url: str | None = None
    intent_llm_api_key: str | None = None
    intent_llm_model: str | None = None
    intent_llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    intent_llm_max_tokens: int | None = Field(default=None, gt=0)
    intent_llm_timeout_seconds: float | None = Field(default=None, gt=0)
    rate_limit_per_minute: int = Field(default=60, gt=0)
    manual_partial_vector_retention_days: int = Field(default=30, gt=0, le=3650)
    manual_extracted_text_retention_days: int = Field(default=90, gt=0, le=3650)
    manual_retention_cleanup_interval_hours: int = Field(default=24, gt=0, le=168)
    rag_min_similarity: float = Field(default=0.45, ge=0.0, le=1.0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,
    )

    @model_validator(mode="after")
    def validate_retention_periods(self) -> "Settings":
        """Validate related retention settings."""
        if self.manual_extracted_text_retention_days < self.manual_partial_vector_retention_days:
            raise ValueError(
                "MANUAL_EXTRACTED_TEXT_RETENTION_DAYS must be at least "
                "MANUAL_PARTIAL_VECTOR_RETENTION_DAYS"
            )
        return self

    @property
    def sqlalchemy_url(self) -> URL:
        """Build a SQLAlchemy URL only from the discrete DB_* settings."""
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.db_username,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )

    @field_validator("cors_origins")
    @classmethod
    def validate_origins(cls, value: str) -> str:
        """Reject empty origin entries while allowing comma-separated env values."""
        if any(not origin.strip() for origin in value.split(",")):
            raise ValueError("CORS_ORIGINS cannot contain empty origins")
        return value

    @property
    def allowed_origins(self) -> list[str]:
        """Return configured CORS origins as a normalized list."""
        return [origin.strip() for origin in self.cors_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached settings instance."""
    return Settings()
