"""Environment-only settings (zero hard-coded keys), budget caps, and retry limits."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfigError(RuntimeError):
    """Raised when the configured LLM provider is missing required settings."""


class Settings(BaseSettings):
    """DeltaCore application settings loaded strictly from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    deltacore_env: str = "development"
    llm_provider: Literal["mock", "gemini", "ollama"] = "mock"
    gemini_api_key: SecretStr = Field(default=SecretStr(""))
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"

    # Guardrails (BR-06)
    max_run_cost_usd: Decimal = Field(default=Decimal("0.50"), gt=0)
    daily_cost_cap_usd: Decimal = Field(default=Decimal("5.00"), gt=0)
    max_patch_retries: int = Field(default=3, ge=1, le=10)
    session_idle_timeout_sec: int = Field(default=300, gt=0)
    rate_limit_per_minute: int = Field(default=60, ge=1)

    # Storage
    database_url: str = "sqlite:///./workspace/deltacore.db"

    def assert_provider_ready(self) -> None:
        """Validate active provider config without exposing secret values or env names."""
        if self.llm_provider == "mock":
            return
        if self.llm_provider == "gemini":
            if not self.gemini_api_key.get_secret_value().strip():
                raise ProviderConfigError(
                    "LLM provider is not configured for requests right now."
                )
            return
        if self.llm_provider == "ollama" and (
            not self.ollama_base_url.strip() or not self.ollama_model.strip()
        ):
            raise ProviderConfigError(
                "Local model provider is not configured for requests right now."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance; call get_settings.cache_clear() in tests if needed."""
    return Settings()