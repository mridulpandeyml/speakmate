"""Application configuration loaded from environment variables and .env."""

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"

PLACEHOLDER_API_KEYS = {"", "your_cohere_api_key_here", "YOUR_COHERE_API_KEY"}


class Settings(BaseModel):
    """Runtime settings for SpeakMate AI."""

    cohere_api_key: str = ""
    cohere_model: str = "command-a-03-2025"
    whisper_model: str = "base"
    api_base_url: str = "http://127.0.0.1:8000"

    @property
    def has_valid_cohere_key(self) -> bool:
        """Return True when a non-placeholder Cohere API key is configured."""
        return self.cohere_api_key.strip() not in PLACEHOLDER_API_KEYS


def get_settings() -> Settings:
    """Load settings from .env and process environment variables."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)

    return Settings(
        cohere_api_key=os.getenv("COHERE_API_KEY", "").strip(),
        cohere_model=os.getenv("COHERE_MODEL", "command-a-03-2025").strip()
        or "command-a-03-2025",
        whisper_model=os.getenv("WHISPER_MODEL", "base").strip() or "base",
        api_base_url=os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip()
        or "http://127.0.0.1:8000",
    )
