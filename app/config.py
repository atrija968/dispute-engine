"""Centralized environment configuration loader (.env + OS environment variables).

OS environment variables (e.g., from Docker Compose) always take precedence over `.env`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

_ENV_LOADED = False
_PLACEHOLDER_KEYS = frozenset({"", "your-gemini-api-key", "changeme", "replace-me"})


def load_environment() -> None:
    """Load `.env` from the project root once without overriding existing env vars."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    project_root = Path(__file__).resolve().parent.parent
    env_file = project_root / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)
    _ENV_LOADED = True


def get_db_url() -> str:
    load_environment()
    return os.getenv("DB_URL", "").strip()


def get_gemini_model() -> str:
    load_environment()
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


def get_google_api_key() -> str:
    load_environment()
    return os.getenv("GOOGLE_API_KEY", "").strip()


def resolve_llm_mode() -> str:
    """Resolve active LLM mode: 'gemini' or 'mock'.

    - LLM_MODE=gemini -> always 'gemini' (strictly requires GOOGLE_API_KEY)
    - LLM_MODE=mock   -> always 'mock' (deterministic local simulator for UI/dev testing)
    - LLM_MODE=auto   -> 'gemini' if GOOGLE_API_KEY is valid, otherwise 'mock'
    """
    load_environment()
    configured = os.getenv("LLM_MODE", "auto").strip().lower()
    if configured == "mock":
        return "mock"
    if configured == "gemini":
        return "gemini"
    # Default: auto
    key = get_google_api_key()
    if key and key.lower() not in _PLACEHOLDER_KEYS:
        return "gemini"
    return "mock"


def get_float_env(name: str, default: float) -> float:
    load_environment()
    raw: Optional[str] = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def get_int_env(name: str, default: int) -> int:
    load_environment()
    raw: Optional[str] = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


# Load `.env` immediately when this module is imported
load_environment()
