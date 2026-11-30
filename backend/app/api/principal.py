"""Authenticated-principal FastAPI dependency (Phase 1).

The application does not ship an end-user authentication system. This dependency
is the single, explicit place where an upstream auth layer plugs in: it reads
``request.state.principal`` (set by that layer) and fails closed with HTTP 401
when nothing valid is present.

No header, query parameter, cookie, or body field can select a principal
directly, so callers cannot impersonate each other over HTTP.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.security.principal import Principal, PrincipalError

AUTHENTICATION_REQUIRED = "authentication_required"


def get_principal(request: Request) -> Principal:
    """Return the upstream-authenticated principal or raise HTTP 401."""
    candidate = getattr(request.state, "principal", None)
    if isinstance(candidate, Principal):
        return candidate
    if isinstance(candidate, str):
        try:
            return Principal(candidate)
        except PrincipalError:
            pass
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={
            "code": AUTHENTICATION_REQUIRED,
            "message": "Authentication is required for this endpoint.",
        },
        headers={"WWW-Authenticate": "Bearer"},
    )


PrincipalDependency = Annotated[Principal, Depends(get_principal)]

__all__ = ["AUTHENTICATION_REQUIRED", "PrincipalDependency", "get_principal"]
