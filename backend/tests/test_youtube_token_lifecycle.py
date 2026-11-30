"""Phase 1 tests: Google token refresh / revocation lifecycle.

These tests never touch the network. A fake transport returns crafted
``(status, body)`` pairs so every validation branch is exercised offline.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.youtube.oauth import (
    OAuthConfig,
    OAuthTransportError,
    YOUTUBE_OAUTH_SCOPES,
)
from app.youtube.token_lifecycle import (
    GOOGLE_REVOKE_URL,
    RefreshTokenRejectedError,
    RefreshTokenTransportError,
    RefreshedTokens,
    RevokeRejectedError,
    RevokeTransportError,
    TokenLifecycle,
    TokenLifecycleError,
)

CLIENT_ID = "test-client-id.apps.googleusercontent.com"
CLIENT_SECRET = "super-secret-client-value"
REDIRECT = "https://app.example.com/api/v1/auth/youtube/callback"
ACCESS = "ya29.access-token-value"
REFRESH = "1//refresh-token-value"


def _config() -> OAuthConfig:
    return OAuthConfig(
        client_id=CLIENT_ID,
        client_secret=SecretStr(CLIENT_SECRET),
        redirect_uri=REDIRECT,
    )


def _payload(**overrides):
    payload = {
        "access_token": ACCESS,
        "expires_in": 3600,
        "token_type": "Bearer",
        "scope": YOUTUBE_OAUTH_SCOPES,
    }
    payload.update(overrides)
    return payload


def _lifecycle(
    *, status: int = 200, payload=None, raw_body: bytes | None = None, error=None
):
    captured: dict = {}

    def transport(url: str, body: bytes, timeout: float):
        captured.update(url=url, body=body, timeout=timeout)
        if error is not None:
            raise error
        if raw_body is not None:
            return SimpleNamespace(status=status, body=raw_body)
        if payload is None:
            return SimpleNamespace(status=status, body=b"")
        return SimpleNamespace(
            status=status, body=json.dumps(payload).encode("utf-8")
        )

    return TokenLifecycle(_config(), transport=transport), captured


# --- refresh: success -------------------------------------------------------

def test_refresh_returns_validated_tokens() -> None:
    lifecycle, captured = _lifecycle(payload=_payload())
    result = lifecycle.refresh(SecretStr(REFRESH))
    assert isinstance(result, RefreshedTokens)
    assert result.access_token.get_secret_value() == ACCESS
    assert result.expires_in == 3600
    assert result.token_type == "Bearer"
    assert result.scope == YOUTUBE_OAUTH_SCOPES
    assert result.refresh_token is None
    assert captured["url"].endswith("/token")
    body = captured["body"].decode("utf-8")
    assert "grant_type=refresh_token" in body
    assert "refresh_token=" in body


def test_refresh_secrets_are_masked_in_repr() -> None:
    lifecycle, _ = _lifecycle(
        payload=_payload(refresh_token="1//rotated-secret-value")
    )
    result = lifecycle.refresh(SecretStr(REFRESH))
    rendered = repr(result)
    assert ACCESS not in rendered
    assert "1//rotated-secret-value" not in rendered
    assert result.refresh_token is not None
    assert result.refresh_token.get_secret_value() == "1//rotated-secret-value"


def test_refresh_allows_absent_scope_and_rotation() -> None:
    payload = _payload()
    payload.pop("scope")
    lifecycle, _ = _lifecycle(payload=payload)
    result = lifecycle.refresh(SecretStr(REFRESH))
    assert result.scope is None
    assert result.refresh_token is None


def test_refresh_accepts_rotated_refresh_token() -> None:
    lifecycle, _ = _lifecycle(payload=_payload(refresh_token="1//new"))
    result = lifecycle.refresh(SecretStr(REFRESH))
    assert result.refresh_token is not None
    assert result.refresh_token.get_secret_value() == "1//new"


# --- refresh: rejection vs transport ---------------------------------------

@pytest.mark.parametrize("code", ["invalid_grant", "invalid_token", "access_denied"])
def test_refresh_rejected_error_codes(code: str) -> None:
    lifecycle, _ = _lifecycle(
        status=400,
        raw_body=json.dumps({"error": code}).encode("utf-8"),
    )
    with pytest.raises(RefreshTokenRejectedError):
        lifecycle.refresh(SecretStr(REFRESH))


def test_refresh_http_400_without_known_code_is_still_rejected() -> None:
    lifecycle, _ = _lifecycle(status=400, raw_body=b"not-json")
    with pytest.raises(RefreshTokenRejectedError):
        lifecycle.refresh(SecretStr(REFRESH))


@pytest.mark.parametrize("status", [401, 403])
def test_refresh_auth_errors_with_known_code_are_rejected(status: int) -> None:
    lifecycle, _ = _lifecycle(
        status=status,
        raw_body=json.dumps({"error": "invalid_grant"}).encode("utf-8"),
    )
    with pytest.raises(RefreshTokenRejectedError):
        lifecycle.refresh(SecretStr(REFRESH))


@pytest.mark.parametrize("status", [401, 403])
def test_refresh_auth_errors_without_known_code_are_transport(status: int) -> None:
    lifecycle, _ = _lifecycle(
        status=status,
        raw_body=json.dumps({"error": "mystery"}).encode("utf-8"),
    )
    with pytest.raises(RefreshTokenTransportError):
        lifecycle.refresh(SecretStr(REFRESH))


@pytest.mark.parametrize("status", [500, 502, 429])
def test_refresh_server_errors_are_transport(status: int) -> None:
    lifecycle, _ = _lifecycle(status=status, raw_body=b"{}")
    with pytest.raises(RefreshTokenTransportError):
        lifecycle.refresh(SecretStr(REFRESH))


# --- refresh: malformed responses -----------------------------------------

@pytest.mark.parametrize(
    "overrides",
    [
        {"access_token": ""},
        {"access_token": None},
        {"access_token": "x" * 5000},
        {"expires_in": 0},
        {"expires_in": 604801},
        {"expires_in": True},
        {"expires_in": "3600"},
        {"expires_in": 3600.5},
        {"token_type": "bearer"},
        {"token_type": None},
        {"scope": "https://www.googleapis.com/auth/youtube.readonly"},
        {"refresh_token": ""},
        {"refresh_token": 123},
    ],
)
def test_refresh_rejects_malformed_payloads(overrides) -> None:
    lifecycle, _ = _lifecycle(payload=_payload(**overrides))
    with pytest.raises(TokenLifecycleError):
        lifecycle.refresh(SecretStr(REFRESH))


def test_refresh_requires_a_nonempty_secret() -> None:
    lifecycle, captured = _lifecycle(payload=_payload())
    with pytest.raises(RefreshTokenRejectedError):
        lifecycle.refresh(SecretStr("   "))
    assert "url" not in captured


def test_refresh_requires_secretstr() -> None:
    lifecycle, _ = _lifecycle(payload=_payload())
    with pytest.raises(RefreshTokenRejectedError):
        lifecycle.refresh(REFRESH)  # type: ignore[arg-type]


def test_refresh_invalid_json_is_transport() -> None:
    lifecycle, _ = _lifecycle(status=200, raw_body=b"{not json")
    with pytest.raises(RefreshTokenTransportError):
        lifecycle.refresh(SecretStr(REFRESH))


def test_refresh_non_object_json_is_transport() -> None:
    lifecycle, _ = _lifecycle(status=200, raw_body=b"[]")
    with pytest.raises(RefreshTokenTransportError):
        lifecycle.refresh(SecretStr(REFRESH))


def test_refresh_transport_exception_never_echoes_the_token() -> None:
    lifecycle, _ = _lifecycle(error=RuntimeError(f"boom {REFRESH}"))
    with pytest.raises(RefreshTokenTransportError) as caught:
        lifecycle.refresh(SecretStr(REFRESH))
    assert REFRESH not in str(caught.value)
    assert ACCESS not in str(caught.value)


def test_refresh_transport_error_is_preserved_as_token_lifecycle_error() -> None:
    lifecycle, _ = _lifecycle(error=OAuthTransportError("offline"))
    with pytest.raises(RefreshTokenTransportError):
        lifecycle.refresh(SecretStr(REFRESH))


# --- revoke ----------------------------------------------------------------

def test_revoke_success() -> None:
    lifecycle, captured = _lifecycle(status=200, raw_body=b"")
    lifecycle.revoke(SecretStr(REFRESH))
    assert captured["url"] == GOOGLE_REVOKE_URL
    assert "token=" in captured["body"].decode("utf-8")


def test_revoke_400_is_rejected() -> None:
    lifecycle, _ = _lifecycle(status=400, raw_body=b"")
    with pytest.raises(RevokeRejectedError):
        lifecycle.revoke(SecretStr(REFRESH))


@pytest.mark.parametrize("status", [500, 503])
def test_revoke_server_error_is_transport(status: int) -> None:
    lifecycle, _ = _lifecycle(status=status, raw_body=b"")
    with pytest.raises(RevokeTransportError):
        lifecycle.revoke(SecretStr(REFRESH))


def test_revoke_requires_secretstr_and_content() -> None:
    lifecycle, _ = _lifecycle(status=200, raw_body=b"")
    with pytest.raises(RevokeRejectedError):
        lifecycle.revoke(REFRESH)  # type: ignore[arg-type]
    with pytest.raises(RevokeRejectedError):
        lifecycle.revoke(SecretStr("  "))


# --- construction ----------------------------------------------------------

@pytest.mark.parametrize("timeout", [0, -1, 61, True, "10"])
def test_timeout_must_be_bounded(timeout) -> None:
    with pytest.raises(TokenLifecycleError):
        TokenLifecycle(_config(), timeout_seconds=timeout)
