"""Google OAuth token refresh and revocation (Phase 1).

Scope
-----
This module owns the two provider calls that the authorization-code exchange in
:mod:`app.youtube.oauth` does not cover:

* ``grant_type=refresh_token`` against the official token endpoint;
* explicit revocation against the official revocation endpoint.

Both calls reuse the same injectable HTTPS transport boundary and the same
strict, credential-free error taxonomy style. No token, code, or client secret
is ever included in an exception message, log line, or ``repr``.

Validation policy
-----------------
* A refresh response MUST contain a non-empty ``access_token``, an integer
  ``expires_in`` in ``1..604800``, and ``token_type == "Bearer"``.
* ``scope`` is OPTIONAL on refresh (Google normally echoes it). When present it
  MUST still include ``youtube.force-ssl``; when absent the caller keeps the
  scopes already stored for the connection.
* ``refresh_token`` is OPTIONAL. When Google omits it, the caller MUST keep the
  existing refresh token (refresh-token rotation is not guaranteed).
* ``invalid_grant`` (expired/revoked refresh token) is a distinct, typed
  failure so the service can invalidate the local connection.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from pydantic import SecretStr

from app.core.config import Settings, get_settings
from app.youtube.oauth import (
    DEFAULT_TIMEOUT_SECONDS,
    GOOGLE_TOKEN_URL,
    OAuthConfig,
    OAuthError,
    OAuthTransport,
    OAuthTransportError,
    YOUTUBE_FORCE_SSL_SCOPE,
)

GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
MAX_TOKEN_CHARACTERS = 4096
_REJECTED_ERROR_CODES = frozenset(
    {"invalid_grant", "invalid_token", "unauthorized_client", "access_denied"}
)


class TokenLifecycleError(RuntimeError):
    """Base class for credential-free refresh/revocation failures."""


class RefreshTokenRejectedError(TokenLifecycleError):
    """Google rejected the refresh token (expired, revoked, or invalid)."""


class RefreshTokenTransportError(TokenLifecycleError):
    """The refresh endpoint was unreachable or returned an unusable response."""


class RevokeRejectedError(TokenLifecycleError):
    """Google rejected the revocation request (the token may be invalid)."""


class RevokeTransportError(TokenLifecycleError):
    """The revocation endpoint was unreachable or failed unexpectedly."""


@dataclass(frozen=True)
class RefreshedTokens:
    """Validated refresh outcome; secrets are masked in every representation."""

    access_token: SecretStr
    expires_in: int
    token_type: str
    scope: str | None
    refresh_token: SecretStr | None = None


def _post(url: str, body: bytes, timeout: float) -> Any:
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return _Response(
                getattr(response, "status", 200), response.read(8192)
            )
    except urllib.error.HTTPError as exc:
        return _Response(exc.code, exc.read(8192) if exc.fp else b"")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OAuthTransportError(
            f"OAuth endpoint unreachable ({type(exc).__name__})"
        ) from exc


@dataclass(frozen=True)
class _Response:
    status: int
    body: bytes


def _error_code(body: Any) -> str | None:
    if not isinstance(body, (bytes, str)):
        return None
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("error")
    return code if isinstance(code, str) else None


def _valid_token(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and len(value) <= MAX_TOKEN_CHARACTERS
    )


class TokenLifecycle:
    """Refresh and revoke Google OAuth tokens with strict validation."""

    def __init__(
        self,
        config: OAuthConfig | None = None,
        *,
        transport: OAuthTransport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._config = config
        self._transport: OAuthTransport = transport or _post
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= 60
        ):
            raise TokenLifecycleError("timeout_seconds is out of bounds")
        self._timeout = float(timeout_seconds)

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, **kwargs: Any
    ) -> "TokenLifecycle":
        return cls(OAuthConfig.from_settings(settings), **kwargs)

    def _require_config(self) -> OAuthConfig:
        if self._config is None:
            self._config = OAuthConfig.from_settings()
        return self._config

    def _call(
        self,
        url: str,
        body: bytes,
        *,
        transport_error: type[TokenLifecycleError],
    ) -> Any:
        try:
            return self._transport(url, body, self._timeout)
        except TokenLifecycleError:
            raise
        except OAuthError as exc:
            raise transport_error(
                f"OAuth endpoint unreachable ({type(exc).__name__})"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - never leak a token or body
            raise transport_error(
                f"OAuth request failed ({type(exc).__name__})"
            ) from exc

    def refresh(self, refresh_token: SecretStr) -> RefreshedTokens:
        """Exchange a refresh token for a new access token."""
        if not isinstance(refresh_token, SecretStr):
            raise RefreshTokenRejectedError("refresh token must be a SecretStr")
        secret = refresh_token.get_secret_value()
        if not _valid_token(secret):
            raise RefreshTokenRejectedError("refresh token is empty or too long")
        config = self._require_config()
        body = urllib.parse.urlencode(
            {
                "client_id": config.client_id,
                "client_secret": config.client_secret.get_secret_value(),
                "refresh_token": secret,
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        response = self._call(
            GOOGLE_TOKEN_URL, body, transport_error=RefreshTokenTransportError
        )
        status = getattr(response, "status", None)
        if not isinstance(status, int):
            raise RefreshTokenTransportError(
                "refresh endpoint returned an invalid status"
            )
        raw_body = getattr(response, "body", None)
        if not isinstance(raw_body, (bytes, str)):
            raise RefreshTokenTransportError("refresh endpoint returned no body")
        if status in (400, 401, 403):
            code = _error_code(raw_body)
            if code in _REJECTED_ERROR_CODES or status == 400:
                raise RefreshTokenRejectedError(
                    "Google rejected the stored refresh token"
                )
            raise RefreshTokenTransportError(
                f"refresh request was rejected (HTTP {status})"
            )
        if not 200 <= status < 300:
            raise RefreshTokenTransportError(
                f"refresh request failed (HTTP {status})"
            )
        try:
            payload = json.loads(raw_body)
        except (ValueError, TypeError) as exc:
            raise RefreshTokenTransportError(
                "refresh response is invalid JSON"
            ) from exc
        if not isinstance(payload, dict):
            raise RefreshTokenTransportError("refresh response is not an object")
        access = payload.get("access_token")
        expires = payload.get("expires_in")
        token_type = payload.get("token_type")
        scope = payload.get("scope")
        refresh = payload.get("refresh_token")
        if not _valid_token(access):
            raise RefreshTokenTransportError(
                "refresh response has no usable access token"
            )
        if (
            isinstance(expires, bool)
            or not isinstance(expires, int)
            or not 1 <= expires <= 604800
        ):
            raise RefreshTokenTransportError(
                "refresh response has an invalid expiry"
            )
        if token_type != "Bearer":
            raise RefreshTokenTransportError(
                "refresh response has an unsupported token type"
            )
        if scope is not None:
            if not isinstance(scope, str) or YOUTUBE_FORCE_SSL_SCOPE not in scope.split():
                raise RefreshTokenRejectedError(
                    "refresh response no longer grants the caption scope"
                )
        if refresh is not None and not _valid_token(refresh):
            raise RefreshTokenTransportError(
                "refresh response has an invalid refresh token"
            )
        return RefreshedTokens(
            access_token=SecretStr(access),
            expires_in=expires,
            token_type=token_type,
            scope=scope,
            refresh_token=SecretStr(refresh) if refresh else None,
        )

    def revoke(self, token: SecretStr) -> None:
        """Ask Google to revoke one access or refresh token."""
        if not isinstance(token, SecretStr):
            raise RevokeRejectedError("token must be a SecretStr")
        secret = token.get_secret_value()
        if not _valid_token(secret):
            raise RevokeRejectedError("token is empty or too long")
        body = urllib.parse.urlencode({"token": secret}).encode("utf-8")
        response = self._call(
            GOOGLE_REVOKE_URL, body, transport_error=RevokeTransportError
        )
        status = getattr(response, "status", None)
        if not isinstance(status, int):
            raise RevokeTransportError("revocation endpoint returned an invalid status")
        if 200 <= status < 300:
            return
        if status == 400:
            raise RevokeRejectedError("Google rejected the revocation request")
        raise RevokeTransportError(
            f"revocation request failed (HTTP {status})"
        )


__all__ = [
    "GOOGLE_REVOKE_URL",
    "MAX_TOKEN_CHARACTERS",
    "RefreshTokenRejectedError",
    "RefreshTokenTransportError",
    "RefreshedTokens",
    "RevokeRejectedError",
    "RevokeTransportError",
    "TokenLifecycle",
    "TokenLifecycleError",
]
