from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent
DATA_SESSIONS_DIR = BACKEND_DIR / "data" / "sessions"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys (Google ADK reads GOOGLE_API_KEY or GEMINI_API_KEY)
    google_api_key: str = ""
    gemini_api_key: str = ""

    # Kaggle API credentials
    kaggle_username: str = ""
    kaggle_key: str = ""
    kaggle_max_bytes: int = 5 * 1024 * 1024  # 5 MB download guardrail

    # ADK / Gemini model config
    adk_model: str = "gemini-3.5-flash-lite"
    adk_fallback_models: list[str] = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]

    # Sample-size guardrails so downloads stay fast & small while experimenting
    default_sample_rows: int = 500
    max_sample_rows: int = 1000
    max_upload_mb: int = 10
    default_stock_period: str = "2y"
    default_stock_interval: str = "1d"

    # Server config
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    def resolved_api_key(self) -> str:
        return (
            self.google_api_key
            or self.gemini_api_key
            or os.getenv("GOOGLE_API_KEY", "")
            or os.getenv("GEMINI_API_KEY", "")
        )

    def has_llm_credentials(self) -> bool:
        return bool(self.resolved_api_key().strip())

    def has_kaggle_credentials(self) -> bool:
        key = self.kaggle_key or os.getenv("KAGGLE_KEY", "") or os.getenv("KAGGLE_API_TOKEN", "")
        return bool(key.strip())

    def resolved_kaggle_key(self) -> str:
        return (self.kaggle_key or os.getenv("KAGGLE_KEY", "") or os.getenv("KAGGLE_API_TOKEN", "")).strip()

    def resolved_kaggle_username(self) -> str:
        return (self.kaggle_username or os.getenv("KAGGLE_USERNAME", "")).strip()


settings = Settings()
DATA_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
