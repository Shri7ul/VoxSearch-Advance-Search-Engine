"""Phase 1 tests: principal-bound, single-use OAuth state store."""
from __future__ import annotations

import pytest

from app.youtube.authorization_state import (
    DEFAULT_STATE_TTL_SECONDS,
    PendingAuthorizationStore,
)
from app.youtube.oauth import OAuthStateError


def test_issue_and_consume_round_trip() -> None:
    store = PendingAuthorizationStore()
    state = store.issue("user-a")
    assert len(state) >= 16
    store.consume(state, "user-a")


def test_state_is_single_use() -> None:
    store = PendingAuthorizationStore()
    state = store.issue("user-a")
    store.consume(state, "user-a")
    with pytest.raises(OAuthStateError):
        store.consume(state, "user-a")


def test_wrong_principal_burns_the_state() -> None:
    store = PendingAuthorizationStore()
    state = store.issue("user-a")
    with pytest.raises(OAuthStateError):
        store.consume(state, "user-b")
    with pytest.raises(OAuthStateError):
        store.consume(state, "user-a")


def test_unknown_or_malformed_state_is_rejected() -> None:
    store = PendingAuthorizationStore()
    for candidate in ("", "short", "x" * 129, None, 123):
        with pytest.raises(OAuthStateError):
            store.consume(candidate, "user-a")  # type: ignore[arg-type]


def test_expired_state_is_rejected(monkeypatch) -> None:
    store = PendingAuthorizationStore(ttl_seconds=10)
    clock = {"now": 1000.0}
    monkeypatch.setattr(
        "app.youtube.authorization_state.time.monotonic", lambda: clock["now"]
    )
    state = store.issue("user-a")
    clock["now"] += 11
    with pytest.raises(OAuthStateError):
        store.consume(state, "user-a")


def test_capacity_evicts_the_oldest_entry() -> None:
    store = PendingAuthorizationStore(max_entries=2)
    first = store.issue("user-a")
    second = store.issue("user-a")
    third = store.issue("user-a")
    with pytest.raises(OAuthStateError):
        store.consume(first, "user-a")
    store.consume(second, "user-a")
    store.consume(third, "user-a")


@pytest.mark.parametrize("principal", ["", "   ", "x" * 129, None, 5])
def test_invalid_principal_cannot_issue(principal) -> None:
    store = PendingAuthorizationStore()
    with pytest.raises(OAuthStateError):
        store.issue(principal)  # type: ignore[arg-type]


def test_invalid_principal_cannot_consume() -> None:
    store = PendingAuthorizationStore()
    state = store.issue("user-a")
    with pytest.raises(OAuthStateError):
        store.consume(state, "   ")


@pytest.mark.parametrize("ttl", [0, -1, 3601, True, "600"])
def test_ttl_must_be_bounded(ttl) -> None:
    with pytest.raises(OAuthStateError):
        PendingAuthorizationStore(ttl_seconds=ttl)


@pytest.mark.parametrize("capacity", [0, -1, 4097, True, "256"])
def test_capacity_must_be_bounded(capacity) -> None:
    with pytest.raises(OAuthStateError):
        PendingAuthorizationStore(max_entries=capacity)


def test_defaults_are_documented() -> None:
    store = PendingAuthorizationStore()
    assert store.ttl_seconds == DEFAULT_STATE_TTL_SECONDS
