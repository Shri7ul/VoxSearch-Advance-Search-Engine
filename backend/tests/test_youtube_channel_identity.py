"""Phase 1 tests: authenticated YouTube channel identity lookup.

No network access: the transport is replaced with a fake returning crafted
JSON. The tests assert strict validation and that the Bearer token never leaks
into an exception message.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.youtube.channel_identity import (
    AuthenticatedChannel,
    ChannelIdentityAuthError,
    ChannelIdentityClient,
    ChannelIdentityError,
    ChannelIdentityTransportError,
    InvalidChannelIdentityResponseError,
    NoChannelForAccountError,
    YOUTUBE_CHANNELS_URL,
    validate_channel_id,
)

TOKEN = "ya29.channel-identity-token"
CHANNEL_ID = "UCabcdefghijklmnopqrstuv"


def _client(*, status: int = 200, body: bytes | None = None, error=None):
    captured: dict = {}

    def transport(url: str, headers: dict[str, str], timeout: float):
        captured.update(url=url, headers=headers, timeout=timeout)
        if error is not None:
            raise error
        return SimpleNamespace(status=status, body=body or b"")

    return ChannelIdentityClient(transport=transport), captured


def _body(**overrides) -> bytes:
    item = {
        "id": CHANNEL_ID,
        "snippet": {"title": "My Channel", "description": "About me"},
    }
    item.update(overrides)
    return json.dumps({"items": [item]}).encode("utf-8")


def test_fetch_returns_validated_channel() -> None:
    client, captured = _client(body=_body())
    channel = client.fetch(SecretStr(TOKEN))
    assert isinstance(channel, AuthenticatedChannel)
    assert channel.youtube_channel_id == CHANNEL_ID
    assert channel.title == "My Channel"
    assert channel.description == "About me"
    assert captured["url"].startswith(YOUTUBE_CHANNELS_URL)
    assert "part=snippet" in captured["url"]
    assert "mine=true" in captured["url"]
    assert captured["headers"]["Authorization"] == f"Bearer {TOKEN}"


def test_fetch_without_description_is_allowed() -> None:
    client, _ = _client(body=_body(snippet={"title": "T"}))
    assert client.fetch(SecretStr(TOKEN)).description is None


def test_no_items_means_no_channel() -> None:
    client, _ = _client(body=b'{"items": []}')
    with pytest.raises(NoChannelForAccountError):
        client.fetch(SecretStr(TOKEN))


def test_multiple_items_are_rejected() -> None:
    body = json.dumps(
        {"items": [{"id": CHANNEL_ID, "snippet": {"title": "A"}}] * 2}
    ).encode("utf-8")
    client, _ = _client(body=body)
    with pytest.raises(InvalidChannelIdentityResponseError):
        client.fetch(SecretStr(TOKEN))


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": ""},
        {"id": "short"},
        {"id": "UCbad/id!"},
        {"id": 123},
        {"snippet": {}},
        {"snippet": {"title": "   "}},
        {"snippet": {"title": 42}},
        {"snippet": {"title": "x" * 513}},
        {"snippet": {"title": "T", "description": 5}},
        {"snippet": {"title": "T", "description": "d" * 5001}},
    ],
)
def test_malformed_channel_items_are_rejected(overrides) -> None:
    body = _body(**overrides)
    client, _ = _client(body=body)
    with pytest.raises(InvalidChannelIdentityResponseError):
        client.fetch(SecretStr(TOKEN))


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b'{"items": {}}',
        b'{"items": ["x"]}',
        b"{}",
    ],
)
def test_malformed_envelopes_are_rejected(body: bytes) -> None:
    client, _ = _client(body=body)
    with pytest.raises(InvalidChannelIdentityResponseError):
        client.fetch(SecretStr(TOKEN))


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failures_are_typed(status: int) -> None:
    client, _ = _client(status=status)
    with pytest.raises(ChannelIdentityAuthError):
        client.fetch(SecretStr(TOKEN))


@pytest.mark.parametrize("status", [500, 502, 429])
def test_server_failures_are_transport(status: int) -> None:
    client, _ = _client(status=status)
    with pytest.raises(ChannelIdentityTransportError):
        client.fetch(SecretStr(TOKEN))


def test_transport_exception_never_echoes_the_token() -> None:
    client, _ = _client(error=RuntimeError(f"boom {TOKEN}"))
    with pytest.raises(ChannelIdentityTransportError) as caught:
        client.fetch(SecretStr(TOKEN))
    assert TOKEN not in str(caught.value)


def test_access_token_must_be_secretstr_and_nonblank() -> None:
    client, captured = _client(body=_body())
    with pytest.raises(ChannelIdentityError):
        client.fetch(TOKEN)  # type: ignore[arg-type]
    with pytest.raises(ChannelIdentityError):
        client.fetch(SecretStr("   "))
    assert "url" not in captured


@pytest.mark.parametrize(
    "value",
    ["UCabcdefghij", "A" * 64, "abc_def-123", "x" * 65, "", "UC space id", None],
)
def test_validate_channel_id(value) -> None:
    if isinstance(value, str) and 10 <= len(value) <= 64 and " " not in value:
        assert validate_channel_id(value) == value
    else:
        with pytest.raises(InvalidChannelIdentityResponseError):
            validate_channel_id(value)


@pytest.mark.parametrize("timeout", [0, -1, 61, True, "10"])
def test_timeout_must_be_bounded(timeout) -> None:
    with pytest.raises(ChannelIdentityError):
        ChannelIdentityClient(timeout_seconds=timeout)
