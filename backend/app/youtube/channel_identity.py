"""Authenticated YouTube channel identity lookup (Phase 1).

After an OAuth code exchange, the service calls
``channels.list(part=snippet, mine=true)`` with the freshly issued Bearer token
to learn WHICH channel the creator actually authorized. The response is
validated before anything is persisted:

* the channel id must be a safe YouTube channel identifier;
* the title must be a non-blank bounded string;
* exactly one item is expected for ``mine=true`` (zero means the Google account
  has no YouTube channel; more than one is treated as a malformed response).

No API key is used here and no token is ever included in an error message.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import SecretStr

YOUTUBE_CHANNELS_URL = "https://www.googleapis.com/youtube/v3/channels"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_TITLE_CHARACTERS = 512
MAX_DESCRIPTION_CHARACTERS = 5000
_CHANNEL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,64}$")


class ChannelIdentityError(RuntimeError):
    """Base class for credential-free channel-identity failures."""


class ChannelIdentityAuthError(ChannelIdentityError):
    """The access token was rejected or lacks the required permission."""


class NoChannelForAccountError(ChannelIdentityError):
    """The authorized Google account has no YouTube channel."""


class InvalidChannelIdentityResponseError(ChannelIdentityError):
    """YouTube returned malformed or unexpected channel data."""


class ChannelIdentityTransportError(ChannelIdentityError):
    """The channel endpoint was unreachable or failed."""


@dataclass(frozen=True)
class AuthenticatedChannel:
    """Validated identity of the channel behind an access token."""

    youtube_channel_id: str
    title: str
    description: str | None = None


@runtime_checkable
class ChannelIdentityTransport(Protocol):
    def __call__(
        self, url: str, headers: dict[str, str], timeout: float
    ) -> Any: ...


def _default_transport(
    url: str, headers: dict[str, str], timeout: float
) -> Any:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return _Response(
                getattr(response, "status", 200), response.read(65536)
            )
    except urllib.error.HTTPError as exc:
        return _Response(exc.code, b"")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ChannelIdentityTransportError(
            f"channel endpoint unreachable ({type(exc).__name__})"
        ) from exc


@dataclass(frozen=True)
class _Response:
    status: int
    body: bytes


def validate_channel_id(value: Any) -> str:
    if not isinstance(value, str) or not _CHANNEL_ID_RE.fullmatch(value):
        raise InvalidChannelIdentityResponseError("invalid YouTube channel id")
    return value


class ChannelIdentityClient:
    """Resolve the authenticated creator's channel with a Bearer token."""

    def __init__(
        self,
        *,
        transport: ChannelIdentityTransport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._transport: ChannelIdentityTransport = transport or _default_transport
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= 60
        ):
            raise ChannelIdentityError("timeout_seconds is out of bounds")
        self._timeout = float(timeout_seconds)

    def fetch(self, access_token: SecretStr) -> AuthenticatedChannel:
        """Return the validated channel for ``access_token``."""
        if not isinstance(access_token, SecretStr):
            raise ChannelIdentityError("access_token must be a SecretStr")
        secret = access_token.get_secret_value()
        if not secret.strip():
            raise ChannelIdentityError("access_token is empty")
        query = urllib.parse.urlencode({"part": "snippet", "mine": "true"})
        headers = {
            "Authorization": f"Bearer {secret}",
            "Accept": "application/json",
        }
        try:
            response = self._transport(
                f"{YOUTUBE_CHANNELS_URL}?{query}", headers, self._timeout
            )
        except ChannelIdentityError:
            raise
        except Exception as exc:  # noqa: BLE001 - never leak the token
            raise ChannelIdentityTransportError(
                f"channel request failed ({type(exc).__name__})"
            ) from exc
        status = getattr(response, "status", None)
        if not isinstance(status, int):
            raise ChannelIdentityTransportError(
                "channel endpoint returned an invalid status"
            )
        if status in (401, 403):
            raise ChannelIdentityAuthError(
                "channel lookup was denied or unauthorized"
            )
        if not 200 <= status < 300:
            raise ChannelIdentityTransportError(
                f"channel request failed (HTTP {status})"
            )
        body = getattr(response, "body", None)
        if not isinstance(body, (bytes, str)):
            raise InvalidChannelIdentityResponseError("channel response has no body")
        try:
            payload = json.loads(body)
        except (ValueError, TypeError) as exc:
            raise InvalidChannelIdentityResponseError(
                "channel response is invalid JSON"
            ) from exc
        if not isinstance(payload, dict) or not isinstance(
            payload.get("items"), list
        ):
            raise InvalidChannelIdentityResponseError(
                "channel response has no items"
            )
        items = payload["items"]
        if not items:
            raise NoChannelForAccountError(
                "the authorized account has no YouTube channel"
            )
        if len(items) != 1:
            raise InvalidChannelIdentityResponseError(
                "channel lookup returned more than one channel"
            )
        item = items[0]
        if not isinstance(item, dict):
            raise InvalidChannelIdentityResponseError("malformed channel item")
        channel_id = validate_channel_id(item.get("id"))
        snippet = item.get("snippet")
        if not isinstance(snippet, dict):
            raise InvalidChannelIdentityResponseError("malformed channel snippet")
        title = snippet.get("title")
        description = snippet.get("description")
        if (
            not isinstance(title, str)
            or not title.strip()
            or len(title) > MAX_TITLE_CHARACTERS
        ):
            raise InvalidChannelIdentityResponseError("invalid channel title")
        if description is not None and (
            not isinstance(description, str)
            or len(description) > MAX_DESCRIPTION_CHARACTERS
        ):
            raise InvalidChannelIdentityResponseError("invalid channel description")
        return AuthenticatedChannel(
            youtube_channel_id=channel_id,
            title=title,
            description=description,
        )


__all__ = [
    "AuthenticatedChannel",
    "ChannelIdentityAuthError",
    "ChannelIdentityClient",
    "ChannelIdentityError",
    "ChannelIdentityTransport",
    "ChannelIdentityTransportError",
    "InvalidChannelIdentityResponseError",
    "NoChannelForAccountError",
    "YOUTUBE_CHANNELS_URL",
    "validate_channel_id",
]
