from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "NexusRAG"
    environment: str = Field(default="development", pattern="^(development|test|staging|production)$")
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    api_prefix: str = "/api/v1"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    redis_url: str = "redis://localhost:6379/0"
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    langchain_project: str = "NexusRAG"
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    embedding_provider: str = "hash-test"
    gemini_embedding_model: str = "gemini-embedding-2"
    embedding_dimension: int = 1536
    tavily_api_key: str | None = None
    decision_provider: str = Field(default="rules", pattern="^(rules|laya|vega|laya\\+vega)$")
    decision_min_confidence: float = Field(default=0.6, ge=0, le=1)
    decision_min_margin: float = Field(default=0.1, ge=0, le=1)
    laya_base_url: str | None = None
    laya_api_key: str | None = None
    laya_timeout_seconds: float = Field(default=2.0, gt=0)
    laya_temperature: float = Field(default=1.0, gt=0)
    vega_model: str = "default"
    vega_long_context_chars: int = Field(default=20_000, ge=1)
    switch_max_fast_chars: int = Field(default=2_000, ge=1)
    grader: str = Field(default="lexical", pattern="^(lexical|decision)$")
    graph_max_retries: int = Field(default=2, ge=0, le=5)
    generation_max_context_chars: int = Field(default=8_000, ge=500)
    reflection_enabled: bool = True
    access_default: str = Field(default="allow", pattern="^(allow|deny)$")
    answer_cache_enabled: bool = False
    answer_cache_threshold: float = Field(default=0.92, gt=0, le=1)
    answer_cache_ttl_seconds: float = Field(default=86_400, gt=0)
    whisper_model: str = "small"
    reflection_checker: str = Field(default="lexical", pattern="^(lexical|decision)$")
    reflection_min_confidence: float = Field(default=0.75, ge=0, le=1)
    web_fallback: bool = False
    tavily_max_results: int = Field(default=5, ge=1, le=20)
    tavily_search_depth: str = Field(default="basic", pattern="^(basic|advanced|fast|ultra-fast)$")
    tavily_timeout_seconds: float = Field(default=10.0, gt=0)
    grade_relevant_threshold: float = Field(default=0.7, ge=0, le=1)
    grade_irrelevant_threshold: float = Field(default=0.3, ge=0, le=1)
    rate_limit_per_minute: float = Field(default=120, ge=0)  # 0 turns rate limiting off
    rate_limit_burst: int = Field(default=30, ge=1)
    request_timeout_seconds: float = Field(default=30.0, gt=0)
    metrics_enabled: bool = True

    @field_validator("api_prefix")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError("api_prefix must start with '/'")
        return value.rstrip("/") or "/"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()

