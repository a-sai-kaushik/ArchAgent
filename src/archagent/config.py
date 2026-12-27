"""Application settings strictly configured for 100% offline local execution."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from archagent.standards import (
    EXTERIOR_WALL_THICKNESS_FT,
    INTERIOR_WALL_THICKNESS_FT,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ALLOWED_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class Settings(BaseSettings):
    """Runtime settings loaded from environment or optional local .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = Field(default="http://localhost:11434")
    llm_model: str = Field(default="llama3.1:8b")
    embed_model: str = Field(default="nomic-embed-text")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    llm_num_ctx: int = Field(default=8192, ge=1024, le=32768)

    kb_dir: Path = Field(default=PROJECT_ROOT / "knowledge_base")
    chroma_dir: Path = Field(default=PROJECT_ROOT / "data" / "chroma_db")
    output_dir: Path = Field(default=PROJECT_ROOT / "outputs")

    anonymized_telemetry: bool = Field(default=False)
    max_critic_iterations: int = Field(default=4, ge=1, le=8)
    default_ceiling_height_ft: float = Field(default=10.0, ge=8.0, le=14.0)
    exterior_wall_thickness_ft: float = Field(default=EXTERIOR_WALL_THICKNESS_FT)  # 9 inches
    interior_wall_thickness_ft: float = Field(default=INTERIOR_WALL_THICKNESS_FT)  # 4.5 inches

    @field_validator("ollama_base_url")
    @classmethod
    def ensure_local_ollama_only(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or (parsed.hostname or "").lower() not in _ALLOWED_LOCAL_HOSTS:
            raise ValueError(
                f"ArchAgent is strictly 100% offline. OLLAMA_BASE_URL must point to localhost/127.0.0.1, got: {value!r}"
            )
        return value.rstrip("/")

    def disable_telemetry_env(self) -> None:
        """Force telemetry-off environment variables before importing ChromaDB."""
        os.environ["ANONYMIZED_TELEMETRY"] = "False"
        os.environ["CHROMA_TELEMETRY_IMPL"] = "none"
        os.environ["SCARF_NO_ANALYTICS"] = "true"


def get_settings() -> Settings:
    """Return initialized Settings with telemetry disabled."""
    settings = Settings()
    settings.disable_telemetry_env()
    return settings
