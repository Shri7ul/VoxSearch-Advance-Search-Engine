"""Phase 1 tests: YouTube OAuth HTTP routes.

A small FastAPI app mounts the real router. The principal, database session,
OAuth workflow, channel-identity client, and credential service are injected
through FastAPI dependency overrides, so no network call or real auth system is
needed. Database persistence uses the real service/repository/models on an
in-memory SQLite database with the ``voxsearch`` schema attached.
"""
from __future__ import annotations

import uuid
from typing import Annotated
from urllib.parse import parse_qs, urlparse

import pytest
from cryptography.fernet import Fernet
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.principal import get_principal
from app.api.youtube_auth import (
    get_channel_identity_client,
    get_credential_service,
    get_oauth_workflow,
    get_pending_authorizations,
    router,
)
from app.db.models import Base, Channel, YouTubeOAuthCredential
from app.db.session import get_db
from app.security.principal import Principal
from app.security.token_cipher import (
    FernetTokenCipher,
    TokenEncryptionNotConfiguredError,
)
from app.services.youtube_credentials import YouTubeCredentialService
from app.youtube.authorization_state import PendingAuthorizationStore
from app.youtube.channel_identity import (
    AuthenticatedChannel,
    ChannelIdentityAuthError,
    ChannelIdentityTransportError,
    InvalidChannelIdentityResponseError,
    NoChannelForAccountError,
)
from app.youtube.oauth import (
    OAuthAuthorizationError,
    OAuthConfigError,
    OAuthTokens,
    OAuthTokenError,
    OAuthTransportError,
    YOUTUBE_OAUTH_SCOPES,
)
from app.youtube.token_lifecycle import RefreshedTokens

ACCESS = "ya29.route-access-secret"
REFRESH = "1//route-refresh-secret"
CHANNEL_ID = "UCabcdefghijklmnopqrstuv"


# --- Fakes -----------------------------------------------------------------

class _Workflow:
    def __init__(self) -> None:
        self.authorization_error: Exception | None = None
        self.callback_error: Exception | None = None
        self.tokens = OAuthTokens(
            access_token=SecretStr(ACCESS),
            expires_in=3600,
            token_type="Bearer",
            scope=YOUTUBE_OAUTH_SCOPES,
            refresh_token=SecretStr(REFRESH),
        )

    def authorization_url(self, state: str | None = None):
        if self.authorization_error is not None:
            raise self.authorization_error
        return f"https://accounts.google.com/o/oauth2/v2/auth?state={state}", state

    def handle_callback(self, *, code, state, error=None):
        if self.callback_error is not None:
            raise self.callback_error
        return self.tokens


class _Identity:
    def __init__(self) -> None:
        self.error: Exception | None = None

    def fetch(self, _token):
        if self.error is not None:
            raise self.error
        return AuthenticatedChannel(
            youtube_channel_id=CHANNEL_ID,
            title="Creator Channel",
            description="A channel",
        )


class _Lifecycle:
    def __init__(self) -> None:
        self.refresh_calls: list[SecretStr] = []
        self.revoke_calls: list[SecretStr] = []
        self.refresh_error: Exception | None = None
        self.revoke_error: Exception | None = None

    def refresh(self, token):
        self.refresh_calls.append(token)
        if self.refresh_error is not None:
            raise self.refresh_error
        return RefreshedTokens(
            access_token=SecretStr("ya29.refreshed"),
            expires_in=3600,
            token_type="Bearer",
            scope=YOUTUBE_OAUTH_SCOPES,
            refresh_token=None,
        )

    def revoke(self, token):
        self.revoke_calls.append(token)
        if self.revoke_error is not None:
            raise self.revoke_error


class _BoomService:
    def connect(self, **_kwargs):
        raise TokenEncryptionNotConfiguredError("missing key")


# --- Harness ---------------------------------------------------------------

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


class _Api:
    def __init__(self) -> None:
        self.engine = _engine()
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.cipher = FernetTokenCipher(SecretStr(Fernet.generate_key().decode()))
        self.lifecycle = _Lifecycle()
        self.pending = PendingAuthorizationStore()
        self.workflow = _Workflow()
        self.identity = _Identity()
        self.app = FastAPI()
        self.app.include_router(router, prefix="/api/v1")

        def _db():
            session = self.Session()
            try:
                yield session
            finally:
                session.close()

        def _service(
            session: Annotated[Session, Depends(get_db)],
        ) -> YouTubeCredentialService:
            return YouTubeCredentialService(
                session, cipher=self.cipher, token_lifecycle=self.lifecycle
            )

        self.app.dependency_overrides[get_db] = _db
        self.app.dependency_overrides[get_oauth_workflow] = lambda: self.workflow
        self.app.dependency_overrides[get_pending_authorizations] = lambda: self.pending
        self.app.dependency_overrides[get_channel_identity_client] = lambda: self.identity
        self.app.dependency_overrides[get_credential_service] = _service
        self.as_principal("user-a")
        self.client = TestClient(self.app)

    def as_principal(self, principal_id: str) -> None:
        self.app.dependency_overrides[get_principal] = lambda: Principal(principal_id)

    def issue_state(self, principal_id: str = "user-a") -> str:
        return self.pending.issue(principal_id)

    def callback(self, state: str, **params):
        return self.client.get(
            "/api/v1/auth/youtube/callback", params={"code": "4/code", "state": state, **params}
        )

    def rows(self) -> list[YouTubeOAuthCredential]:
        with self.Session() as session:
            return list(session.scalars(select(YouTubeOAuthCredential)).all())

    def close(self) -> None:
        self.engine.dispose()


@pytest.fixture
def api():
    created = _Api()
    try:
        yield created
    finally:
        created.close()


def _state_from(response) -> str:
    url = response.json()["authorization_url"]
    return parse_qs(urlparse(url).query)["state"][0]


# --- authorize -------------------------------------------------------------

def test_authorize_returns_consent_url_and_binds_state(api) -> None:
    response = api.client.get("/api/v1/auth/youtube/authorize")
    assert response.status_code == 200
    body = response.json()
    assert body["authorization_url"].startswith("https://accounts.google.com/")
    assert body["state_expires_in_seconds"] == 600
    assert response.headers["cache-control"] == "no-store"
    # The state is principal-bound: only the issuing principal can consume it.
    api.pending.consume(_state_from(response), "user-a")


def test_authorize_fails_closed_without_a_principal(api) -> None:
    api.app.dependency_overrides.pop(get_principal, None)
    response = api.client.get("/api/v1/auth/youtube/authorize")
    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "authentication_required"
    assert response.headers["www-authenticate"] == "Bearer"


def test_authorize_reports_missing_configuration(api) -> None:
    api.workflow.authorization_error = OAuthConfigError("missing")
    response = api.client.get("/api/v1/auth/youtube/authorize")
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "oauth_not_configured"


# --- callback validation ---------------------------------------------------

def test_callback_requires_state(api) -> None:
    response = api.client.get("/api/v1/auth/youtube/callback", params={"code": "x"})
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_state"


def test_callback_rejects_unknown_state(api) -> None:
    response = api.callback("u" * 32)
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_state"


def test_callback_rejects_state_bound_to_another_principal(api) -> None:
    state = api.issue_state("user-b")
    response = api.callback(state)
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_state"
    # The state is burned even though the principal did not match.
    with pytest.raises(Exception):
        api.pending.consume(state, "user-b")


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (OAuthAuthorizationError("denied"), 400, "authorization_denied"),
        (OAuthTokenError("bad"), 502, "token_exchange_rejected"),
        (OAuthTransportError("down"), 502, "token_exchange_unavailable"),
        (OAuthConfigError("missing"), 503, "oauth_not_configured"),
    ],
)
def test_callback_maps_workflow_failures(api, error, status, code) -> None:
    api.workflow.callback_error = error
    response = api.callback(api.issue_state())
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (NoChannelForAccountError("none"), 409, "no_youtube_channel"),
        (ChannelIdentityAuthError("denied"), 502, "channel_lookup_denied"),
        (
            InvalidChannelIdentityResponseError("bad"),
            502,
            "channel_lookup_invalid",
        ),
        (ChannelIdentityTransportError("down"), 502, "channel_lookup_failed"),
    ],
)
def test_callback_maps_channel_lookup_failures(api, error, status, code) -> None:
    api.identity.error = error
    response = api.callback(api.issue_state())
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code


def test_callback_fails_closed_without_token_encryption(api) -> None:
    api.app.dependency_overrides[get_credential_service] = lambda: _BoomService()
    response = api.callback(api.issue_state())
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "token_encryption_not_configured"


# --- callback success ------------------------------------------------------

def test_callback_persists_a_token_free_connection(api) -> None:
    response = api.callback(api.issue_state())
    assert response.status_code == 200
    body = response.json()
    assert body["connected"] is True
    connection = body["connection"]
    assert set(connection) == {
        "credential_id",
        "channel_id",
        "youtube_channel_id",
        "channel_title",
        "scopes",
        "access_token_expires_at",
        "connected_at",
        "refresh_token_present",
        "last_refreshed_at",
    }
    assert connection["youtube_channel_id"] == CHANNEL_ID
    assert connection["refresh_token_present"] is True
    assert ACCESS not in response.text
    assert REFRESH not in response.text
    assert response.headers["cache-control"] == "no-store"

    rows = api.rows()
    assert len(rows) == 1
    assert ACCESS not in rows[0].access_token_ciphertext
    assert rows[0].principal_id == "user-a"


def test_callback_state_is_single_use(api) -> None:
    state = api.issue_state()
    assert api.callback(state).status_code == 200
    second = api.callback(state)
    assert second.status_code == 400
    assert second.json()["detail"]["code"] == "invalid_state"


# --- connections list ------------------------------------------------------

def test_list_connections_is_empty_initially(api) -> None:
    response = api.client.get("/api/v1/auth/youtube/connections")
    assert response.status_code == 200
    assert response.json() == {"connections": []}
    assert response.headers["cache-control"] == "no-store"


def test_list_connections_returns_only_the_callers_rows(api) -> None:
    assert api.callback(api.issue_state("user-a")).status_code == 200
    api.as_principal("user-b")
    assert api.callback(api.issue_state("user-b")).status_code == 200

    response = api.client.get("/api/v1/auth/youtube/connections")
    assert response.status_code == 200
    connections = response.json()["connections"]
    assert len(connections) == 1
    assert connections[0]["youtube_channel_id"] == CHANNEL_ID
    assert ACCESS not in response.text
    assert REFRESH not in response.text

    api.as_principal("user-a")
    assert len(
        api.client.get("/api/v1/auth/youtube/connections").json()["connections"]
    ) == 1
    api.as_principal("user-c")
    assert api.client.get("/api/v1/auth/youtube/connections").json() == {
        "connections": []
    }


# --- refresh ---------------------------------------------------------------

def test_refresh_unknown_connection_is_404(api) -> None:
    response = api.client.post(
        f"/api/v1/auth/youtube/connections/{uuid.uuid4()}/refresh"
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "connection_not_found"


def test_refresh_another_principals_connection_is_404(api) -> None:
    assert api.callback(api.issue_state("user-a")).status_code == 200
    credential_id = api.rows()[0].id
    api.as_principal("user-b")
    response = api.client.post(
        f"/api/v1/auth/youtube/connections/{credential_id}/refresh"
    )
    assert response.status_code == 404


def test_refresh_returns_updated_summary(api) -> None:
    assert api.callback(api.issue_state()).status_code == 200
    credential_id = api.rows()[0].id
    response = api.client.post(
        f"/api/v1/auth/youtube/connections/{credential_id}/refresh"
    )
    assert response.status_code == 200
    assert response.json()["connection"]["credential_id"] == str(credential_id)
    assert len(api.lifecycle.refresh_calls) == 1
    assert response.headers["cache-control"] == "no-store"


def test_refresh_without_refresh_token_requires_reconnect(api) -> None:
    api.workflow.tokens = OAuthTokens(
        access_token=SecretStr(ACCESS),
        expires_in=3600,
        token_type="Bearer",
        scope=YOUTUBE_OAUTH_SCOPES,
        refresh_token=None,
    )
    assert api.callback(api.issue_state()).status_code == 200
    credential_id = api.rows()[0].id
    response = api.client.post(
        f"/api/v1/auth/youtube/connections/{credential_id}/refresh"
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "reconnect_required"


def test_invalid_credential_id_is_rejected_by_validation(api) -> None:
    response = api.client.post("/api/v1/auth/youtube/connections/not-a-uuid/refresh")
    assert response.status_code == 422


# --- disconnect ------------------------------------------------------------

def test_disconnect_unknown_connection_is_404(api) -> None:
    response = api.client.post(
        f"/api/v1/auth/youtube/connections/{uuid.uuid4()}/disconnect"
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "connection_not_found"


def test_disconnect_revokes_and_deletes_locally(api) -> None:
    assert api.callback(api.issue_state()).status_code == 200
    credential_id = api.rows()[0].id
    response = api.client.post(
        f"/api/v1/auth/youtube/connections/{credential_id}/disconnect"
    )
    assert response.status_code == 200
    body = response.json()
    assert body["disconnected"] is True
    assert body["remote_revoked"] is True
    assert body["remote_error"] is None
    assert len(api.lifecycle.revoke_calls) == 1
    assert api.rows() == []


def test_disconnect_deletes_even_if_remote_revoke_fails(api) -> None:
    from app.youtube.token_lifecycle import RevokeTransportError

    assert api.callback(api.issue_state()).status_code == 200
    credential_id = api.rows()[0].id
    api.lifecycle.revoke_error = RevokeTransportError("offline")
    response = api.client.post(
        f"/api/v1/auth/youtube/connections/{credential_id}/disconnect"
    )
    assert response.status_code == 200
    body = response.json()
    assert body["remote_revoked"] is False
    assert body["remote_error"] == "unavailable"
    assert api.rows() == []
