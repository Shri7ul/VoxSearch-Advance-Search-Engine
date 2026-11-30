"""The authenticated-principal boundary (Phase 1).

VoxSearch currently has no end-user identity system. Phase 1 therefore does NOT
invent one. Instead it defines a single, explicit integration point:

* an upstream authentication layer (session middleware, reverse-proxy identity,
  or an auth service) sets ``request.state.principal`` to either a
  :class:`Principal` instance or its opaque string id;
* :func:`get_principal` converts that value into a validated :class:`Principal`;
* when nothing is set, the dependency fails closed with HTTP 401.

Consequences, documented honestly:

* The YouTube OAuth routes cannot be used anonymously.
* No ``X-Principal-Id``-style header is trusted, so a caller cannot choose its
  own identity over HTTP.
* Cross-principal isolation is enforced in the persistence queries, but its
  real-world correctness depends on the upstream identity system that does not
  exist yet. Account-isolation verification therefore remains BLOCKED.
"""
from __future__ import annotations

from dataclasses import dataclass

MAX_PRINCIPAL_ID_CHARACTERS = 128


class PrincipalError(ValueError):
    """A principal id is missing, malformed, or out of bounds."""


def validate_principal_id(value: object) -> str:
    """Return a validated opaque principal id or raise :class:`PrincipalError`."""
    if not isinstance(value, str):
        raise PrincipalError("principal id must be a string")
    principal = value.strip()
    if not principal:
        raise PrincipalError("principal id must not be blank")
    if len(principal) > MAX_PRINCIPAL_ID_CHARACTERS:
        raise PrincipalError("principal id is too long")
    if not all(ch.isprintable() for ch in principal):
        raise PrincipalError("principal id contains control characters")
    return principal


@dataclass(frozen=True)
class Principal:
    """An already-authenticated caller identity (opaque to VoxSearch)."""

    id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", validate_principal_id(self.id))


__all__ = [
    "MAX_PRINCIPAL_ID_CHARACTERS",
    "Principal",
    "PrincipalError",
    "validate_principal_id",
]
