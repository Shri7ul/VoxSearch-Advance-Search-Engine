"""YouTube OAuth credential persistence and lifecycle (Phase 1).

Responsibilities
----------------
* Persist access/refresh tokens ONLY as authenticated ciphertext, one row per
  (principal, channel) connection.
* Preserve an existing refresh token when Google omits a replacement.
* Refresh access tokens before use when they are expired or about to expire.
* Invalidate the local connection when Google reports ``invalid_grant``.
* Revoke at the provider on disconnect, and ALWAYS remove the local row even if
  the remote revocation fails (a failed remote call must never leave a usable
  local credential behind).
* Scope every read by ``principal_id``; one principal can never read or mutate
  another principal's connection.

Security boundaries
-------------------
* Token encryption is mandatory. If ``OAUTH_TOKEN_ENCRYPTION_KEY`` is missing
  or invalid, :class:`~app.security.token_cipher.TokenEncryptionNotConfiguredError`
  propagates and NOTHING is persisted.
* Provider calls happen OUTSIDE database transactions.
* No token, ciphertext, client secret, or provider response body is logged or
  included in an exception message.
* This service never returns decrypted tokens over HTTP; only
  :class:`ConnectionSummary` (token-free) is safe for transport.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import SecretStr
from sqlalchemy.orm import Session

from app.db.models import Channel, YouTubeOAuthCredential
from app.repositories.channel_repository import ChannelRepository
from app.repositories.youtube_credentials import YouTubeCredentialRepository
from app.security.principal import PrincipalError, validate_principal_id
from app.security.token_cipher import (
    FernetTokenCipher,
    TokenCipher,
    TokenDecryptionError,
    TokenEncryptionError,
)
from app.services import VoxSearchServiceError, transaction
from app.youtube.channel_identity import AuthenticatedChannel
from app.youtube.oauth import OAuthTokens, YOUTUBE_FORCE_SSL_SCOPE
from app.youtube.token_lifecycle import (
    RefreshTokenRejectedError,
    RevokeRejectedError,
    TokenLifecycle,
    TokenLifecycleError,
)

DEFAULT_REFRESH_SKEW_SECONDS = 60
MAX_REFRESH_SKEW_SECONDS = 3600
REMOTE_ERROR_REJECTED = "rejected"
REMOTE_ERROR_UNAVAILABLE = "unavailable"
REMOTE_ERROR_UNDECRYPTABLE = "undecryptable"


class YouTubeCredentialError(VoxSearchServiceError):
    """Base class for credential-free Phase 1 failures."""


class InvalidCredentialInputError(YouTubeCredentialError, ValueError):
    """Credential input is malformed or out of bounds."""


class CredentialNotFoundError(YouTubeCredentialError):
    """No credential exists for this principal (also used for other owners)."""


class CredentialReauthenticationRequiredError(YouTubeCredentialError):
    """The connection cannot be refreshed and the creator must reconnect."""


class CredentialRefreshError(YouTubeCredentialError):
    """A refresh was attempted but the provider/transport failed."""


@dataclass(frozen=True)
class ConnectionSummary:
    """Token-free description of one connection, safe for HTTP transport."""

    credential_id: uuid.UUID
    channel_id: uuid.UUID
    youtube_channel_id: str
    channel_title: str
    scopes: tuple[str, ...]
    access_token_expires_at: datetime
    connected_at: datetime
    refresh_token_present: bool
    last_refreshed_at: datetime | None


@dataclass(frozen=True)
class CredentialTokens:
    """Decrypted tokens for INTERNAL service-to-service use only."""

    access_token: SecretStr
    refresh_token: SecretStr | None
    scopes: tuple[str, ...]
    access_token_expires_at: datetime
    youtube_channel_id: str
    channel_id: uuid.UUID


@dataclass(frozen=True)
class DisconnectResult:
    """Outcome of a local disconnect plus the best-effort remote revocation."""

    credential_id: uuid.UUID
    remote_revoked: bool
    remote_error: str | None


def _stored_utc(value: datetime) -> datetime:
    """Normalize a value read from the database to aware UTC.

    PostgreSQL returns ``timestamptz`` values as aware datetimes, but some
    drivers (and the SQLite test harness) return naive values. Assuming UTC is
    the only safe interpretation because every value this service writes is
    timezone-aware UTC.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _optional_stored_utc(value: datetime | None) -> datetime | None:
    return None if value is None else _stored_utc(value)


class YouTubeCredentialService:
    """Own transactions for encrypted credential persistence and lifecycle."""

    def __init__(
        self,
        session: Session,
        *,
        credentials: YouTubeCredentialRepository | None = None,
        channels: ChannelRepository | None = None,
        cipher: TokenCipher | None = None,
        token_lifecycle: TokenLifecycle | None = None,
    ) -> None:
        self._session = session
        self._credentials = credentials or YouTubeCredentialRepository(session)
        self._channels = channels or ChannelRepository(session)
        self._cipher = cipher
        self._lifecycle = token_lifecycle

    # --- Lazily configured collaborators (fail closed when absent) ---------

    def _require_cipher(self) -> TokenCipher:
        if self._cipher is None:
            self._cipher = FernetTokenCipher.from_settings()
        return self._cipher

    def _require_lifecycle(self) -> TokenLifecycle:
        if self._lifecycle is None:
            self._lifecycle = TokenLifecycle.from_settings()
        return self._lifecycle

    # --- Validation helpers -------------------------------------------------

    @staticmethod
    def _principal(value: object) -> str:
        try:
            return validate_principal_id(value)
        except PrincipalError as exc:
            raise InvalidCredentialInputError("invalid principal id") from exc

    @staticmethod
    def _now(value: datetime | None) -> datetime:
        current = value or datetime.now(timezone.utc)
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise InvalidCredentialInputError("now must be timezone-aware")
        return current

    @staticmethod
    def _validate_scopes(scope: str) -> tuple[str, ...]:
        if not isinstance(scope, str) or not scope.strip():
            raise InvalidCredentialInputError("granted scopes are missing")
        scopes = tuple(scope.split())
        if YOUTUBE_FORCE_SSL_SCOPE not in scopes:
            raise InvalidCredentialInputError(
                "caption access requires youtube.force-ssl scope"
            )
        return scopes

    def _summary(
        self, row: YouTubeOAuthCredential, channel: Channel
    ) -> ConnectionSummary:
        return ConnectionSummary(
            credential_id=row.id,
            channel_id=channel.id,
            youtube_channel_id=channel.youtube_channel_id,
            channel_title=channel.title,
            scopes=tuple(row.scopes.split()),
            access_token_expires_at=_stored_utc(row.access_token_expires_at),
            connected_at=_stored_utc(row.created_at),
            refresh_token_present=bool(row.refresh_token_ciphertext),
            last_refreshed_at=_optional_stored_utc(row.last_refreshed_at),
        )

    def _decrypt(self, row: YouTubeOAuthCredential, ciphertext: str) -> SecretStr:
        cipher = self._require_cipher()
        if row.encryption_key_id != cipher.key_id:
            raise TokenDecryptionError(
                "credential was encrypted with a different key version"
            )
        return SecretStr(cipher.decrypt(ciphertext))

    def _load(
        self, principal_id: str, credential_id: uuid.UUID
    ) -> YouTubeOAuthCredential:
        if not isinstance(credential_id, uuid.UUID):
            raise InvalidCredentialInputError("credential id must be a UUID")
        row = self._credentials.get_by_id_for_principal(
            credential_id=credential_id, principal_id=principal_id
        )
        if row is None:
            raise CredentialNotFoundError("credential was not found")
        return row

    # --- Connect / list -----------------------------------------------------

    def connect(
        self,
        *,
        principal_id: str,
        tokens: OAuthTokens,
        channel: AuthenticatedChannel,
        now: datetime | None = None,
    ) -> ConnectionSummary:
        """Create or refresh one connection after a successful OAuth exchange.

        The channel row is created/updated and the credential upserted inside ONE
        transaction. If the new token response omits ``refresh_token`` and a
        credential already exists, the stored refresh token is preserved.
        """
        principal = self._principal(principal_id)
        if not isinstance(tokens, OAuthTokens):
            raise InvalidCredentialInputError("tokens must be OAuthTokens")
        if not isinstance(channel, AuthenticatedChannel):
            raise InvalidCredentialInputError(
                "channel must be an AuthenticatedChannel"
            )
        if tokens.token_type != "Bearer":
            raise InvalidCredentialInputError("unsupported token type")
        if (
            isinstance(tokens.expires_in, bool)
            or not isinstance(tokens.expires_in, int)
            or not 1 <= tokens.expires_in <= 604800
        ):
            raise InvalidCredentialInputError("token expiry is out of bounds")
        self._validate_scopes(tokens.scope)
        current = self._now(now)
        cipher = self._require_cipher()
        access_ciphertext = cipher.encrypt(tokens.access_token.get_secret_value())
        refresh_ciphertext = (
            cipher.encrypt(tokens.refresh_token.get_secret_value())
            if tokens.refresh_token is not None
            else None
        )
        expires_at = current + timedelta(seconds=tokens.expires_in)

        with transaction(self._session):
            channel_row = self._channels.get_channel_by_youtube_id(
                channel.youtube_channel_id
            )
            if channel_row is None:
                channel_row = self._channels.create_channel(
                    youtube_channel_id=channel.youtube_channel_id,
                    title=channel.title,
                    description=channel.description,
                )
            else:
                channel_row = self._channels.update_channel(
                    channel_row,
                    title=channel.title,
                    description=channel.description,
                )
            existing = self._credentials.get_by_principal_and_channel(
                principal_id=principal, channel_id=channel_row.id
            )
            if existing is None:
                row = self._credentials.create_credential(
                    principal_id=principal,
                    channel_id=channel_row.id,
                    access_token_ciphertext=access_ciphertext,
                    refresh_token_ciphertext=refresh_ciphertext,
                    token_type=tokens.token_type,
                    scopes=tokens.scope,
                    access_token_expires_at=expires_at,
                    encryption_key_id=cipher.key_id,
                )
            else:
                # Never re-label an old ciphertext with a new key id: that would
                # make the preserved refresh token undecryptable. If the key
                # version changed, the old refresh token is discarded and the
                # creator must reconnect (or supply a new refresh token).
                preserved = (
                    existing.refresh_token_ciphertext
                    if existing.encryption_key_id == cipher.key_id
                    else None
                )
                row = self._credentials.update_tokens(
                    existing,
                    access_token_ciphertext=access_ciphertext,
                    refresh_token_ciphertext=(
                        refresh_ciphertext
                        if refresh_ciphertext is not None
                        else preserved
                    ),
                    token_type=tokens.token_type,
                    scopes=tokens.scope,
                    access_token_expires_at=expires_at,
                    encryption_key_id=cipher.key_id,
                    last_refreshed_at=existing.last_refreshed_at,
                )
        return self._summary(row, channel_row)

    def list_connections(self, principal_id: str) -> tuple[ConnectionSummary, ...]:
        principal = self._principal(principal_id)
        rows = self._credentials.list_for_principal(principal)
        return tuple(self._summary(row, channel) for row, channel in rows)

    # --- Read / refresh -----------------------------------------------------

    def get_tokens(
        self,
        *,
        principal_id: str,
        credential_id: uuid.UUID,
        refresh_skew_seconds: int = DEFAULT_REFRESH_SKEW_SECONDS,
        now: datetime | None = None,
    ) -> CredentialTokens:
        """Return decrypted tokens, refreshing shortly before expiry.

        Internal use only (caption acquisition). Never expose the result over
        HTTP.
        """
        principal = self._principal(principal_id)
        if (
            isinstance(refresh_skew_seconds, bool)
            or not isinstance(refresh_skew_seconds, int)
            or not 0 <= refresh_skew_seconds <= MAX_REFRESH_SKEW_SECONDS
        ):
            raise InvalidCredentialInputError("refresh skew is out of bounds")
        current = self._now(now)
        row = self._load(principal, credential_id)
        channel = self._channels.get_channel_by_id(row.channel_id)
        if channel is None:
            raise CredentialNotFoundError("credential channel was not found")
        if _stored_utc(row.access_token_expires_at) <= current + timedelta(
            seconds=refresh_skew_seconds
        ):
            row = self._refresh_row(row, current)
        access = self._decrypt(row, row.access_token_ciphertext)
        refresh = (
            self._decrypt(row, row.refresh_token_ciphertext)
            if row.refresh_token_ciphertext
            else None
        )
        return CredentialTokens(
            access_token=access,
            refresh_token=refresh,
            scopes=tuple(row.scopes.split()),
            access_token_expires_at=_stored_utc(row.access_token_expires_at),
            youtube_channel_id=channel.youtube_channel_id,
            channel_id=channel.id,
        )

    def refresh_connection(
        self,
        *,
        principal_id: str,
        credential_id: uuid.UUID,
        now: datetime | None = None,
    ) -> ConnectionSummary:
        """Force one refresh and return the updated token-free summary."""
        principal = self._principal(principal_id)
        current = self._now(now)
        row = self._load(principal, credential_id)
        channel = self._channels.get_channel_by_id(row.channel_id)
        if channel is None:
            raise CredentialNotFoundError("credential channel was not found")
        row = self._refresh_row(row, current)
        return self._summary(row, channel)

    def _refresh_row(
        self, row: YouTubeOAuthCredential, now: datetime
    ) -> YouTubeOAuthCredential:
        if not row.refresh_token_ciphertext:
            raise CredentialReauthenticationRequiredError(
                "the connection has no refresh token; reconnect is required"
            )
        refresh_token = self._decrypt(row, row.refresh_token_ciphertext)
        lifecycle = self._require_lifecycle()
        try:
            refreshed = lifecycle.refresh(refresh_token)
        except RefreshTokenRejectedError as exc:
            self._invalidate(row)
            raise CredentialReauthenticationRequiredError(
                "Google rejected the stored refresh token; reconnect is required"
            ) from exc
        except TokenLifecycleError as exc:
            raise CredentialRefreshError(
                "the access token could not be refreshed"
            ) from exc
        scopes = refreshed.scope or row.scopes
        if YOUTUBE_FORCE_SSL_SCOPE not in scopes.split():
            raise CredentialRefreshError(
                "the refreshed token no longer grants the caption scope"
            )
        cipher = self._require_cipher()
        access_ciphertext = cipher.encrypt(
            refreshed.access_token.get_secret_value()
        )
        refresh_ciphertext = (
            cipher.encrypt(refreshed.refresh_token.get_secret_value())
            if refreshed.refresh_token is not None
            else row.refresh_token_ciphertext
        )
        expires_at = now + timedelta(seconds=refreshed.expires_in)
        with transaction(self._session):
            return self._credentials.update_tokens(
                row,
                access_token_ciphertext=access_ciphertext,
                refresh_token_ciphertext=refresh_ciphertext,
                token_type=refreshed.token_type,
                scopes=scopes,
                access_token_expires_at=expires_at,
                encryption_key_id=cipher.key_id,
                last_refreshed_at=now,
            )

    def _invalidate(self, row: YouTubeOAuthCredential) -> None:
        with transaction(self._session):
            self._credentials.delete_credential(row)

    # --- Disconnect ---------------------------------------------------------

    def disconnect(
        self,
        *,
        principal_id: str,
        credential_id: uuid.UUID,
        now: datetime | None = None,
    ) -> DisconnectResult:
        """Revoke at Google when possible, then ALWAYS delete the local row.

        If the provider call fails (rejected, unavailable, or the local token
        cannot be decrypted), the local credential is still removed. The result
        reports the remote outcome so the caller can tell the creator to revoke
        the app's access in their Google account manually.
        """
        principal = self._principal(principal_id)
        self._now(now)  # validates the optional clock argument
        row = self._load(principal, credential_id)
        credential_id = row.id
        remote_revoked = False
        remote_error: str | None = None
        try:
            token = (
                self._decrypt(row, row.refresh_token_ciphertext)
                if row.refresh_token_ciphertext
                else self._decrypt(row, row.access_token_ciphertext)
            )
        except TokenEncryptionError:
            remote_error = REMOTE_ERROR_UNDECRYPTABLE
        else:
            try:
                self._require_lifecycle().revoke(token)
                remote_revoked = True
            except RevokeRejectedError:
                remote_error = REMOTE_ERROR_REJECTED
            except TokenLifecycleError:
                remote_error = REMOTE_ERROR_UNAVAILABLE
        with transaction(self._session):
            self._credentials.delete_credential(row)
        return DisconnectResult(
            credential_id=credential_id,
            remote_revoked=remote_revoked,
            remote_error=remote_error,
        )


__all__ = [
    "ConnectionSummary",
    "CredentialNotFoundError",
    "CredentialReauthenticationRequiredError",
    "CredentialRefreshError",
    "CredentialTokens",
    "DEFAULT_REFRESH_SKEW_SECONDS",
    "DisconnectResult",
    "InvalidCredentialInputError",
    "REMOTE_ERROR_REJECTED",
    "REMOTE_ERROR_UNDECRYPTABLE",
    "REMOTE_ERROR_UNAVAILABLE",
    "YouTubeCredentialError",
    "YouTubeCredentialService",
]
