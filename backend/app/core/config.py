"""Centralized application settings.

Values are read from environment variables (case-insensitive) and, when present,
from a local `.env` file. Safe defaults are provided so the service runs locally
with no configuration at all. ``DATABASE_URL`` is optional and is only required
when a database connection is actually requested (see :mod:`app.db.session`).
"""
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the VoxSearch backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "voxsearch-backend"
    app_env: str = "development"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # Supabase PostgreSQL connection string (Goal 05, connection-only).
    # Optional so the app and GET /health work with no database configured; a
    # clear, credential-free error is raised only when a DB connection is
    # actually requested. SecretStr masks the value in repr/str.
    database_url: SecretStr | None = None

    # Goal 34: optional YouTube Data API authentication. The key is SecretStr so
    # repr/str never reveal it; the base URL is public and fixed by default.
    youtube_api_key: SecretStr | None = None
    youtube_api_base_url: str = "https://www.googleapis.com/youtube/v3"

    # Goal 37: creator authorization (OAuth web-server flow). Secrets use
    # SecretStr so repr/str never reveal them. The redirect URI is fixed by
    # configuration; arbitrary callback destinations are never accepted.
    oauth_client_id: str | None = None
    oauth_client_secret: SecretStr | None = None
    oauth_redirect_uri: str | None = None

    # Phase 1: at-rest encryption for persisted YouTube OAuth tokens.
    # Optional so the app still imports and serves non-YouTube routes without
    # it; token persistence/decryption FAILS CLOSED when the key is absent or
    # invalid. The key is a Fernet key (32 url-safe base64-encoded bytes) and
    # the id is stored alongside each ciphertext to support future rotation.
    oauth_token_encryption_key: SecretStr | None = None
    oauth_token_encryption_key_id: str = "v1"

    # Goal 39: Redis queue setup. Password is SecretStr; no connection is
    # opened at import time and no `.env` file is read directly.
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: SecretStr | None = None
    redis_queue_key: str = "voxsearch:jobs"

    # Goal 41: bounded domain-level retry policy for failed background jobs.
    retry_max_attempts: int = 3
    retry_base_delay_seconds: float = 1.0
    retry_max_delay_seconds: float = 30.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide cached ``Settings`` instance."""
    return Settings()
