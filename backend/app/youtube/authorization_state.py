"""Principal-bound, single-use OAuth authorization state (Phase 1).

Why a second state store?
-------------------------
:class:`app.youtube.oauth.OAuthStateStore` proves that a callback corresponds to
an authorization request that THIS PROCESS issued. It does not know which
authenticated principal started the flow. Without that binding, an attacker
could start a flow, complete consent with their own Google account, and hand the
callback URL to another signed-in user (login CSRF), attaching the attacker's
channel credentials to the victim's account.

This store binds each state to the principal that requested it and enforces:

* cryptographically random 32-byte states (url-safe base64);
* a bounded TTL (default 10 minutes) and a hard entry cap;
* single use: the state is popped on the FIRST callback attempt, whether it
  succeeds or fails;
* principal match: a callback presented by a different principal burns the
  state and is rejected.

The workflow's own state store is still used during the code exchange, so both
layers must accept the same state before a token is issued.
"""
from __future__ import annotations

import hmac
import secrets
import threading
import time

from app.security.principal import PrincipalError, validate_principal_id
from app.youtube.oauth import OAuthStateError

DEFAULT_STATE_TTL_SECONDS = 600.0
MAX_STATE_ENTRIES = 256
MIN_STATE_CHARACTERS = 16
MAX_STATE_CHARACTERS = 128


class PendingAuthorizationStore:
    """Bounded, TTL-based, principal-bound, single-use state store."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_STATE_TTL_SECONDS,
        max_entries: int = MAX_STATE_ENTRIES,
    ) -> None:
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not 1 <= ttl_seconds <= 3600
        ):
            raise OAuthStateError("pending authorization TTL is out of bounds")
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or not 1 <= max_entries <= 4096
        ):
            raise OAuthStateError("pending authorization capacity is out of bounds")
        self._ttl = float(ttl_seconds)
        self._max_entries = max_entries
        self._states: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    @property
    def ttl_seconds(self) -> float:
        return self._ttl

    def _prune(self, now: float) -> None:
        self._states = {
            state: entry
            for state, entry in self._states.items()
            if entry[1] > now
        }
        while len(self._states) >= self._max_entries:
            oldest = min(self._states, key=lambda key: self._states[key][1])
            del self._states[oldest]

    def issue(self, principal_id: str) -> str:
        """Issue a new state bound to ``principal_id``."""
        try:
            principal = validate_principal_id(principal_id)
        except PrincipalError as exc:
            raise OAuthStateError("principal id is invalid") from exc
        state = secrets.token_urlsafe(32)
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            self._states[state] = (principal, now + self._ttl)
        return state

    def consume(self, state: object, principal_id: str) -> None:
        """Validate and burn ``state``; reject a different principal."""
        if (
            not isinstance(state, str)
            or not MIN_STATE_CHARACTERS <= len(state) <= MAX_STATE_CHARACTERS
        ):
            raise OAuthStateError("invalid OAuth state")
        try:
            principal = validate_principal_id(principal_id)
        except PrincipalError as exc:
            raise OAuthStateError("principal id is invalid") from exc
        with self._lock:
            entry = self._states.pop(state, None)
        if entry is None:
            raise OAuthStateError("OAuth state is unknown, expired or already used")
        bound_principal, expires = entry
        if expires <= time.monotonic():
            raise OAuthStateError("OAuth state is unknown, expired or already used")
        if not hmac.compare_digest(bound_principal, principal):
            raise OAuthStateError("OAuth state was issued for a different principal")


__all__ = [
    "DEFAULT_STATE_TTL_SECONDS",
    "MAX_STATE_ENTRIES",
    "PendingAuthorizationStore",
]
