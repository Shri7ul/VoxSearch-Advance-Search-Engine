"""Phase 1 tests: encrypted OAuth credential persistence and lifecycle.

A real SQLAlchemy session runs against an in-memory SQLite database with the
``voxsearch`` schema attached. Only the two Phase 1 tables are created, because
the full PostgreSQL schema uses constructs SQLite does not implement (regex
CHECKs, pgvector). The service, repository, and models under test are the real
ones; only the provider transport/cipher key is injected.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import create_engine, event, select
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, Channel, YouTubeOAuthCredential
from app.security.token_cipher import (
    FernetTokenCipher,
    TokenDecryptionError,
    TokenEncryptionNotConfiguredError,
)
from app.services import youtube_credentials as youtube_credentials_module
from app.services.youtube_credentials import (
    REMOTE_ERROR_REJECTED,
    REMOTE_ERROR_UNDECRYPTABLE,
    REMOTE_ERROR_UNAVAILABLE,
    CredentialNotFoundError,
    CredentialReauthenticationRequiredError,
    InvalidCredentialInputError,
    YouTubeCredentialService,
)
from app.youtube.channel_identity import AuthenticatedChannel
from app.youtube.oauth import OAuthTokens, YOUTUBE_OAUTH_SCOPES
from app.youtube.token_lifecycle import (
    RefreshTokenRejectedError,
    RefreshedTokens,
    RevokeRejectedError,
    RevokeTransportError,
)

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
ACCESS = "ya29.access-token-secret"
REFRESH = "1//refresh-token-secret"
CHANNEL_ID = "UCabcdefghijklmnopqrstuv"
OTHER_CHANNEL_ID = "UCzyxwvutsrqponmlkjihgfe"


# --- Harness ---------------------------------------------------------------

class _FakeLifecycle:
    def __init__(self) -> None:
        self.refresh_result = RefreshedTokens(
            access_token=SecretStr("ya29.refreshed-access"),
            expires_in=3600,
            token_type="Bearer",
            scope=YOUTUBE_OAUTH_SCOPES,
            refresh_token=None,
        )
        self.refresh_error: Exception | None = None
        self.revoke_error: Exception | None = None
        self.refresh_calls: list[SecretStr] = []
        self.revoke_calls: list[SecretStr] = []

    def refresh(self, token: SecretStr) -> RefreshedTokens:
        self.refresh_calls.append(token)
        if self.refresh_error is not None:
            raise self.refresh_error
        return self.refresh_result

    def revoke(self, token: SecretStr) -> None:
        self.revoke_calls.append(token)
        if self.revoke_error is not None:
            raise self.revoke_error


def _engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    def _setup(conn, _record):
        conn.execute("ATTACH DATABASE ':memory:' AS voxsearch")
        conn.create_function(
            "btrim",
            1,
            lambda value: value.strip() if isinstance(value, str) else value,
        )

    event.listen(engine, "connect", _setup)
    Base.metadata.create_all(
        engine, tables=[Channel.__table__, YouTubeOAuthCredential.__table__]
    )
    return engine


class _Harness:
    def __init__(self) -> None:
        self.engine = _engine()
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.cipher = FernetTokenCipher(SecretStr(Fernet.generate_key().decode()))
        self.lifecycle = _FakeLifecycle()
        self.session = self.Session()
        self.service = YouTubeCredentialService(
            self.session, cipher=self.cipher, token_lifecycle=self.lifecycle
        )

    def close(self) -> None:
        self.session.close()
        self.engine.dispose()

    def tokens(self, **overrides) -> OAuthTokens:
        payload = {
            "access_token": SecretStr(ACCESS),
            "expires_in": 3600,
            "token_type": "Bearer",
            "scope": YOUTUBE_OAUTH_SCOPES,
            "refresh_token": SecretStr(REFRESH),
        }
        payload.update(overrides)
        return OAuthTokens(**payload)

    def channel(self, channel_id: str = CHANNEL_ID) -> AuthenticatedChannel:
        return AuthenticatedChannel(
            youtube_channel_id=channel_id,
            title="Creator Channel",
            description="A channel",
        )

    def connect(self, *, principal="user-a", **overrides):
        return self.service.connect(
            principal_id=principal,
            tokens=self.tokens(**overrides),
            channel=self.channel(),
            now=NOW,
        )

    def counts(self) -> tuple[int, int]:
        with self.Session() as session:
            credentials = len(
                session.scalars(select(YouTubeOAuthCredential)).all()
            )
            channels = len(session.scalars(select(Channel)).all())
        return credentials, channels

    def rows(self) -> list[YouTubeOAuthCredential]:
        with self.Session() as session:
            return list(session.scalars(select(YouTubeOAuthCredential)).all())


@pytest.fixture
def harness():
    created = _Harness()
    try:
        yield created
    finally:
        created.close()


# --- connect ---------------------------------------------------------------

def test_connect_persists_ciphertext_only(harness) -> None:
    summary = harness.connect()
    assert summary.refresh_token_present is True
    assert summary.youtube_channel_id == CHANNEL_ID
    assert summary.channel_title == "Creator Channel"

    rows = harness.rows()
    assert len(rows) == 1
    row = rows[0]
    assert row.access_token_ciphertext != ACCESS
    assert ACCESS not in row.access_token_ciphertext
    assert row.refresh_token_ciphertext is not None
    assert REFRESH not in row.refresh_token_ciphertext
    assert row.encryption_key_id == "v1"
    assert row.principal_id == "user-a"
    assert harness.cipher.decrypt(row.access_token_ciphertext) == ACCESS
    assert harness.cipher.decrypt(row.refresh_token_ciphertext) == REFRESH


def test_connect_upsert_preserves_refresh_token_when_omitted(harness) -> None:
    first = harness.connect()
    second = harness.connect(
        access_token=SecretStr("ya29.second-access"), refresh_token=None
    )
    assert second.credential_id == first.credential_id
    rows = harness.rows()
    assert len(rows) == 1
    assert harness.cipher.decrypt(rows[0].access_token_ciphertext) == (
        "ya29.second-access"
    )
    assert rows[0].refresh_token_ciphertext is not None
    assert harness.cipher.decrypt(rows[0].refresh_token_ciphertext) == REFRESH


def test_connect_upsert_replaces_refresh_token_when_present(harness) -> None:
    harness.connect()
    harness.connect(refresh_token=SecretStr("1//rotated"))
    rows = harness.rows()
    assert rows[0].refresh_token_ciphertext is not None
    assert harness.cipher.decrypt(rows[0].refresh_token_ciphertext) == "1//rotated"


def test_key_version_change_does_not_relabel_old_refresh_ciphertext(
    harness,
) -> None:
    summary = harness.connect()
    rotated = FernetTokenCipher(
        SecretStr(Fernet.generate_key().decode()), key_id="v2"
    )
    rotated_service = YouTubeCredentialService(
        harness.session, cipher=rotated, token_lifecycle=harness.lifecycle
    )
    # Reconnect WITHOUT a new refresh token. The old ciphertext was encrypted
    # under v1, so it must not be preserved and relabeled as v2.
    updated = rotated_service.connect(
        principal_id="user-a",
        tokens=harness.tokens(refresh_token=None),
        channel=harness.channel(),
        now=NOW,
    )
    assert updated.credential_id == summary.credential_id
    assert updated.refresh_token_present is False
    rows = harness.rows()
    assert len(rows) == 1
    assert rows[0].encryption_key_id == "v2"
    assert rows[0].refresh_token_ciphertext is None
    assert rotated.decrypt(rows[0].access_token_ciphertext) == ACCESS


def test_same_channel_different_principal_gets_a_separate_row(harness) -> None:
    harness.connect(principal="user-a")
    harness.connect(principal="user-b")
    assert harness.counts()[0] == 2


def test_connect_validation_failures_persist_nothing(harness) -> None:
    with pytest.raises(InvalidCredentialInputError):
        harness.service.connect(
            principal_id="user-a",
            tokens=harness.tokens(scope="https://www.googleapis.com/auth/youtube.readonly"),
            channel=harness.channel(),
            now=NOW,
        )
    with pytest.raises(InvalidCredentialInputError):
        harness.service.connect(
            principal_id="   ",
            tokens=harness.tokens(),
            channel=harness.channel(),
            now=NOW,
        )
    with pytest.raises(InvalidCredentialInputError):
        harness.service.connect(
            principal_id="user-a",
            tokens="not-tokens",  # type: ignore[arg-type]
            channel=harness.channel(),
            now=NOW,
        )
    with pytest.raises(InvalidCredentialInputError):
        harness.service.connect(
            principal_id="user-a",
            tokens=harness.tokens(),
            channel=harness.channel(),
            now=datetime(2026, 1, 1),  # naive
        )
    with pytest.raises(InvalidCredentialInputError):
        harness.service.connect(
            principal_id="user-a",
            tokens=harness.tokens(token_type="MAC"),
            channel=harness.channel(),
            now=NOW,
        )
    for expires_in in (0, 604801, True, "3600"):
        with pytest.raises(InvalidCredentialInputError):
            harness.service.connect(
                principal_id="user-a",
                tokens=harness.tokens(expires_in=expires_in),
                channel=harness.channel(),
                now=NOW,
            )
    assert harness.counts() == (0, 0)


def test_connect_fails_closed_without_encryption_key(harness, monkeypatch) -> None:
    def _missing(cls, settings=None):
        raise TokenEncryptionNotConfiguredError("missing key")

    monkeypatch.setattr(
        youtube_credentials_module.FernetTokenCipher,
        "from_settings",
        classmethod(_missing),
    )
    service = YouTubeCredentialService(
        harness.session, token_lifecycle=harness.lifecycle
    )
    with pytest.raises(TokenEncryptionNotConfiguredError):
        service.connect(
            principal_id="user-a",
            tokens=harness.tokens(),
            channel=harness.channel(),
            now=NOW,
        )
    assert harness.counts() == (0, 0)


# --- reads -----------------------------------------------------------------

def test_list_connections_is_principal_scoped(harness) -> None:
    harness.connect(principal="user-a")
    harness.connect(principal="user-b")
    assert len(harness.service.list_connections("user-a")) == 1
    assert len(harness.service.list_connections("user-b")) == 1
    assert harness.service.list_connections("user-c") == ()


def test_get_tokens_decrypts_without_refresh(harness) -> None:
    summary = harness.connect()
    tokens = harness.service.get_tokens(
        principal_id="user-a", credential_id=summary.credential_id, now=NOW
    )
    assert tokens.access_token.get_secret_value() == ACCESS
    assert tokens.refresh_token is not None
    assert tokens.refresh_token.get_secret_value() == REFRESH
    assert tokens.youtube_channel_id == CHANNEL_ID
    assert tokens.scopes == tuple(YOUTUBE_OAUTH_SCOPES.split())
    assert harness.lifecycle.refresh_calls == []


def test_get_tokens_refreshes_when_expired(harness) -> None:
    summary = harness.connect(expires_in=1)
    tokens = harness.service.get_tokens(
        principal_id="user-a",
        credential_id=summary.credential_id,
        now=NOW + timedelta(seconds=30),
    )
    assert tokens.access_token.get_secret_value() == "ya29.refreshed-access"
    assert len(harness.lifecycle.refresh_calls) == 1
    rows = harness.rows()
    assert harness.cipher.decrypt(rows[0].access_token_ciphertext) == (
        "ya29.refreshed-access"
    )
    # Refresh-token rotation is optional; the original is preserved.
    assert rows[0].refresh_token_ciphertext is not None
    assert harness.cipher.decrypt(rows[0].refresh_token_ciphertext) == REFRESH
    assert rows[0].last_refreshed_at is not None


def test_rejected_refresh_invalidates_the_local_connection(harness) -> None:
    summary = harness.connect(expires_in=1)
    harness.lifecycle.refresh_error = RefreshTokenRejectedError("revoked")
    with pytest.raises(CredentialReauthenticationRequiredError):
        harness.service.get_tokens(
            principal_id="user-a",
            credential_id=summary.credential_id,
            now=NOW + timedelta(seconds=30),
        )
    assert harness.counts()[0] == 0


def test_connection_without_refresh_token_requires_reconnect(harness) -> None:
    summary = harness.connect(expires_in=1, refresh_token=None)
    with pytest.raises(CredentialReauthenticationRequiredError):
        harness.service.get_tokens(
            principal_id="user-a",
            credential_id=summary.credential_id,
            now=NOW + timedelta(seconds=30),
        )


def test_other_principal_cannot_read_or_refresh(harness) -> None:
    summary = harness.connect(principal="user-a")
    with pytest.raises(CredentialNotFoundError):
        harness.service.get_tokens(
            principal_id="user-b",
            credential_id=summary.credential_id,
            now=NOW,
        )
    with pytest.raises(CredentialNotFoundError):
        harness.service.refresh_connection(
            principal_id="user-b", credential_id=summary.credential_id, now=NOW
        )


def test_unknown_credential_is_not_found(harness) -> None:
    with pytest.raises(CredentialNotFoundError):
        harness.service.get_tokens(
            principal_id="user-a", credential_id=uuid.uuid4(), now=NOW
        )
    with pytest.raises(InvalidCredentialInputError):
        harness.service.get_tokens(
            principal_id="user-a",
            credential_id="not-a-uuid",  # type: ignore[arg-type]
            now=NOW,
        )


def test_different_key_id_cannot_decrypt(harness) -> None:
    summary = harness.connect()
    other = FernetTokenCipher(
        SecretStr(Fernet.generate_key().decode()), key_id="v2"
    )
    wrong = YouTubeCredentialService(
        harness.session, cipher=other, token_lifecycle=harness.lifecycle
    )
    with pytest.raises(TokenDecryptionError):
        wrong.get_tokens(
            principal_id="user-a", credential_id=summary.credential_id, now=NOW
        )


def test_refresh_connection_forces_a_refresh(harness) -> None:
    summary = harness.connect()
    refreshed = harness.service.refresh_connection(
        principal_id="user-a", credential_id=summary.credential_id, now=NOW
    )
    assert refreshed.credential_id == summary.credential_id
    assert refreshed.last_refreshed_at is not None
    assert len(harness.lifecycle.refresh_calls) == 1


# --- disconnect ------------------------------------------------------------

def test_disconnect_revokes_and_deletes(harness) -> None:
    summary = harness.connect()
    result = harness.service.disconnect(
        principal_id="user-a", credential_id=summary.credential_id, now=NOW
    )
    assert result.remote_revoked is True
    assert result.remote_error is None
    assert len(harness.lifecycle.revoke_calls) == 1
    assert harness.counts()[0] == 0


@pytest.mark.parametrize(
    ("error", "label"),
    [
        (RevokeRejectedError("rejected"), REMOTE_ERROR_REJECTED),
        (RevokeTransportError("offline"), REMOTE_ERROR_UNAVAILABLE),
    ],
)
def test_disconnect_deletes_even_when_remote_revoke_fails(
    harness, error, label
) -> None:
    summary = harness.connect()
    harness.lifecycle.revoke_error = error
    result = harness.service.disconnect(
        principal_id="user-a", credential_id=summary.credential_id, now=NOW
    )
    assert result.remote_revoked is False
    assert result.remote_error == label
    assert harness.counts()[0] == 0


def test_disconnect_deletes_when_local_token_is_undecryptable(harness) -> None:
    summary = harness.connect()
    other = FernetTokenCipher(
        SecretStr(Fernet.generate_key().decode()), key_id="v2"
    )
    wrong = YouTubeCredentialService(
        harness.session, cipher=other, token_lifecycle=harness.lifecycle
    )
    result = wrong.disconnect(
        principal_id="user-a", credential_id=summary.credential_id, now=NOW
    )
    assert result.remote_revoked is False
    assert result.remote_error == REMOTE_ERROR_UNDECRYPTABLE
    assert harness.counts()[0] == 0


def test_disconnect_rejects_another_principal(harness) -> None:
    summary = harness.connect(principal="user-a")
    with pytest.raises(CredentialNotFoundError):
        harness.service.disconnect(
            principal_id="user-b", credential_id=summary.credential_id, now=NOW
        )
    assert harness.counts()[0] == 1
