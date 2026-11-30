"""Authenticated encryption for persisted OAuth tokens (Phase 1).

Design
------
OAuth access and refresh tokens are bearer credentials: anyone holding them can
act as the connected creator. They are therefore encrypted at rest with
``cryptography``'s Fernet construction (AES-128-CBC + HMAC-SHA256, with a
random IV and an authentication tag). Ciphertext is stored as an ASCII string;
the key id is stored next to it so a future key rotation can re-encrypt rows
incrementally.

Key requirements
----------------
``OAUTH_TOKEN_ENCRYPTION_KEY`` must be a valid Fernet key: 32 random bytes,
url-safe base64 encoded (44 characters). Generate one with::

    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

``OAUTH_TOKEN_ENCRYPTION_KEY_ID`` is a short non-secret label (default ``v1``).
Changing the key without a matching rotation/re-encryption step makes existing
rows undecryptable; decryption then fails closed with a typed error instead of
returning partial or plaintext data.

Fail-closed behaviour
---------------------
* No key configured -> :class:`TokenEncryptionNotConfiguredError` on the first
  encrypt/decrypt attempt. The application still imports and starts.
* Invalid key material -> the same typed error (never a silent fallback to
  plaintext).
* Tampered/invalid ciphertext -> :class:`TokenDecryptionError`.
* A row encrypted under a different key id is rejected before decryption.

Limitations (documented, not hidden)
------------------------------------
* This protects data at rest (database dumps, backups, accidental reads). It
  does NOT protect against an attacker who can read the process environment.
* Key storage, rotation, and KMS integration are deployment responsibilities;
  the environment variable is the simplest supported mechanism.
* ``cryptography`` is imported lazily so the rest of the application can be
  imported and tested without it. Token persistence cannot be used without it.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import SecretStr

from app.core.config import Settings, get_settings

MAX_KEY_ID_CHARACTERS = 32
MIN_KEY_ID_CHARACTERS = 1


class TokenEncryptionError(RuntimeError):
    """Base class for credential-free token-encryption failures."""


class TokenEncryptionNotConfiguredError(TokenEncryptionError):
    """Encryption key material is missing, invalid, or unavailable."""


class TokenDecryptionError(TokenEncryptionError):
    """Stored ciphertext could not be authenticated or decrypted."""


@runtime_checkable
class TokenCipher(Protocol):
    """Minimal encrypt/decrypt boundary used by the credential service."""

    key_id: str

    def encrypt(self, plaintext: str) -> str: ...

    def decrypt(self, ciphertext: str) -> str: ...


def validate_key_id(value: object) -> str:
    """Return a validated, non-secret key label."""
    if not isinstance(value, str):
        raise TokenEncryptionNotConfiguredError(
            "token encryption key id must be a string"
        )
    label = value.strip()
    if not MIN_KEY_ID_CHARACTERS <= len(label) <= MAX_KEY_ID_CHARACTERS:
        raise TokenEncryptionNotConfiguredError(
            "token encryption key id is out of bounds"
        )
    if not all(ch.isprintable() for ch in label):
        raise TokenEncryptionNotConfiguredError(
            "token encryption key id contains control characters"
        )
    return label


class FernetTokenCipher:
    """Fernet-backed authenticated encryption with a key-version label."""

    def __init__(self, key: SecretStr | str, *, key_id: str = "v1") -> None:
        if isinstance(key, SecretStr):
            raw = key.get_secret_value()
        elif isinstance(key, str):
            raw = key
        else:
            raise TokenEncryptionNotConfiguredError(
                "token encryption key must be a SecretStr"
            )
        if not raw or not raw.strip():
            raise TokenEncryptionNotConfiguredError(
                "token encryption key is not configured"
            )
        self.key_id = validate_key_id(key_id)
        try:
            from cryptography.fernet import Fernet
        except ImportError as exc:  # pragma: no cover - dependency present in tests
            raise TokenEncryptionNotConfiguredError(
                "the cryptography package is required for token encryption"
            ) from exc
        try:
            self._fernet = Fernet(raw.strip().encode("ascii"))
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise TokenEncryptionNotConfiguredError(
                "token encryption key is not a valid Fernet key"
            ) from exc

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "FernetTokenCipher":
        """Build the cipher from application settings, failing closed if absent."""
        cfg = settings or get_settings()
        key = cfg.oauth_token_encryption_key
        if key is None:
            raise TokenEncryptionNotConfiguredError(
                "OAUTH_TOKEN_ENCRYPTION_KEY is not configured"
            )
        return cls(key, key_id=cfg.oauth_token_encryption_key_id)

    def encrypt(self, plaintext: str) -> str:
        """Encrypt one non-empty token and return ASCII ciphertext."""
        if not isinstance(plaintext, str) or not plaintext:
            raise TokenEncryptionNotConfiguredError(
                "only non-empty token strings can be encrypted"
            )
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt(self, ciphertext: str) -> str:
        """Authenticate and decrypt one stored token."""
        from cryptography.fernet import InvalidToken

        if not isinstance(ciphertext, str) or not ciphertext:
            raise TokenDecryptionError("stored token ciphertext is empty")
        try:
            return self._fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
        except (InvalidToken, UnicodeDecodeError, UnicodeEncodeError, TypeError) as exc:
            raise TokenDecryptionError(
                "stored token ciphertext could not be decrypted"
            ) from exc


__all__ = [
    "FernetTokenCipher",
    "TokenCipher",
    "TokenDecryptionError",
    "TokenEncryptionError",
    "TokenEncryptionNotConfiguredError",
    "validate_key_id",
]
