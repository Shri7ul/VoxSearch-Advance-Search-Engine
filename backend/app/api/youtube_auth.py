"""YouTube OAuth HTTP routes (Phase 1).

Endpoints (mounted under ``API_PREFIX``, e.g. ``/api/v1/auth/youtube/...``):

* ``GET  /auth/youtube/authorize``                      - start consent
* ``GET  /auth/youtube/callback``                       - finish consent
* ``GET  /auth/youtube/connections``                    - list connections
* ``POST /auth/youtube/connections/{id}/refresh``       - force a refresh
* ``POST /auth/youtube/connections/{id}/disconnect``    - revoke + disconnect

Security properties
-------------------
* Every route requires the upstream-authenticated principal and fails closed
  with HTTP 401 when none is configured.
* The authorization URL is returned as JSON; no caller-supplied redirect URL is
  ever accepted, so there is no open-redirect surface.
* State is principal-bound and single-use (see
  :class:`app.youtube.authorization_state.PendingAuthorizationStore`).
* Callback inputs are bounded by FastAPI validation before any work happens.
* Tokens, authorization codes, state values, client secrets, and provider
  response bodies are NEVER included in a response or error message.
* Responses that contain an authorization URL or connection metadata are marked
  ``Cache-Control: no-store``.
* Error responses use one shape: ``{"detail": {"code", "message"}}``.
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.principal import get_principal
from app.db.session import get_db
from app.security.principal import Principal
from app.security.token_cipher import TokenEncryptionNotConfiguredError
from app.services.youtube_credentials import (
    ConnectionSummary,
    CredentialNotFoundError,
    CredentialReauthenticationRequiredError,
    CredentialRefreshError,
    InvalidCredentialInputError,
    YouTubeCredentialService,
)
from app.youtube.authorization_state import PendingAuthorizationStore
from app.youtube.channel_identity import (
    ChannelIdentityAuthError,
    ChannelIdentityClient,
    ChannelIdentityError,
    InvalidChannelIdentityResponseError,
    NoChannelForAccountError,
)
from app.youtube.oauth import (
    OAuthAuthorizationError,
    OAuthConfigError,
    OAuthError,
    OAuthStateError,
    OAuthTokenError,
    OAuthTransportError,
    OAuthWorkflow,
)

router = APIRouter(prefix="/auth/youtube", tags=["youtube-auth"])

NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
}


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


def get_oauth_workflow(request: Request) -> OAuthWorkflow:
    """Process-wide OAuth workflow (state store shared across requests)."""
    workflow = getattr(request.app.state, "youtube_oauth_workflow", None)
    if workflow is None:
        workflow = OAuthWorkflow()
        request.app.state.youtube_oauth_workflow = workflow
    return workflow


def get_pending_authorizations(request: Request) -> PendingAuthorizationStore:
    """Process-wide principal-bound pending-authorization store."""
    store = getattr(request.app.state, "youtube_pending_authorizations", None)
    if store is None:
        store = PendingAuthorizationStore()
        request.app.state.youtube_pending_authorizations = store
    return store


def get_channel_identity_client(request: Request) -> ChannelIdentityClient:
    client = getattr(request.app.state, "youtube_channel_identity_client", None)
    if client is None:
        client = ChannelIdentityClient()
        request.app.state.youtube_channel_identity_client = client
    return client


def get_credential_service(
    session: Annotated[Session, Depends(get_db)],
) -> YouTubeCredentialService:
    return YouTubeCredentialService(session)


def _summary_dict(summary: ConnectionSummary) -> dict[str, object]:
    """Serialize a connection WITHOUT any token material."""
    return {
        "credential_id": str(summary.credential_id),
        "channel_id": str(summary.channel_id),
        "youtube_channel_id": summary.youtube_channel_id,
        "channel_title": summary.channel_title,
        "scopes": list(summary.scopes),
        "access_token_expires_at": summary.access_token_expires_at.isoformat(),
        "connected_at": summary.connected_at.isoformat(),
        "refresh_token_present": summary.refresh_token_present,
        "last_refreshed_at": (
            summary.last_refreshed_at.isoformat()
            if summary.last_refreshed_at is not None
            else None
        ),
    }


@router.get("/authorize")
def authorize(
    principal: Annotated[Principal, Depends(get_principal)],
    workflow: Annotated[OAuthWorkflow, Depends(get_oauth_workflow)],
    pending: Annotated[
        PendingAuthorizationStore, Depends(get_pending_authorizations)
    ],
) -> JSONResponse:
    """Start the OAuth flow and return Google's consent URL."""
    try:
        state = pending.issue(principal.id)
        url, _ = workflow.authorization_url(state=state)
    except OAuthConfigError:
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "oauth_not_configured",
            "YouTube OAuth is not configured.",
        )
    except OAuthError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "oauth_unavailable",
            "The authorization flow could not be started.",
        )
    return JSONResponse(
        {
            "authorization_url": url,
            "state_expires_in_seconds": int(pending.ttl_seconds),
        },
        headers=NO_STORE_HEADERS,
    )


@router.get("/callback")
def callback(
    principal: Annotated[Principal, Depends(get_principal)],
    workflow: Annotated[OAuthWorkflow, Depends(get_oauth_workflow)],
    pending: Annotated[
        PendingAuthorizationStore, Depends(get_pending_authorizations)
    ],
    identity: Annotated[
        ChannelIdentityClient, Depends(get_channel_identity_client)
    ],
    credentials: Annotated[
        YouTubeCredentialService, Depends(get_credential_service)
    ],
    code: Annotated[str | None, Query(max_length=512)] = None,
    state: Annotated[str | None, Query(max_length=128)] = None,
    error: Annotated[str | None, Query(max_length=64)] = None,
) -> JSONResponse:
    """Validate the callback, exchange the code, and persist the connection."""
    if state is None:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "invalid_state",
            "The OAuth state is missing or invalid.",
        )
    try:
        pending.consume(state, principal.id)
    except OAuthStateError:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "invalid_state",
            "The OAuth state is missing, expired, already used, or bound to another account.",
        )
    try:
        tokens = workflow.handle_callback(code=code, state=state, error=error)
    except OAuthStateError:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "invalid_state",
            "The OAuth state is missing or invalid.",
        )
    except OAuthAuthorizationError:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "authorization_denied",
            "YouTube authorization was denied or could not be completed.",
        )
    except OAuthTokenError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "token_exchange_rejected",
            "Google rejected the authorization code.",
        )
    except OAuthTransportError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "token_exchange_unavailable",
            "The token endpoint could not be reached.",
        )
    except OAuthConfigError:
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "oauth_not_configured",
            "YouTube OAuth is not configured.",
        )
    except OAuthError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "token_exchange_failed",
            "The authorization code could not be exchanged.",
        )

    try:
        channel = identity.fetch(tokens.access_token)
    except NoChannelForAccountError:
        raise _error(
            status.HTTP_409_CONFLICT,
            "no_youtube_channel",
            "The authorized Google account has no YouTube channel.",
        )
    except ChannelIdentityAuthError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "channel_lookup_denied",
            "The connected account could not be used to read its channel.",
        )
    except InvalidChannelIdentityResponseError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "channel_lookup_invalid",
            "YouTube returned an invalid channel response.",
        )
    except ChannelIdentityError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "channel_lookup_failed",
            "The connected channel could not be read.",
        )

    try:
        summary = credentials.connect(
            principal_id=principal.id, tokens=tokens, channel=channel
        )
    except TokenEncryptionNotConfiguredError:
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "token_encryption_not_configured",
            "Secure token storage is not configured.",
        )
    except InvalidCredentialInputError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "invalid_credentials",
            "The authorization response could not be stored.",
        )
    return JSONResponse(
        {"connected": True, "connection": _summary_dict(summary)},
        headers=NO_STORE_HEADERS,
    )


@router.get("/connections")
def list_connections(
    principal: Annotated[Principal, Depends(get_principal)],
    credentials: Annotated[
        YouTubeCredentialService, Depends(get_credential_service)
    ],
) -> JSONResponse:
    """List the caller's connections without any token material."""
    summaries = credentials.list_connections(principal.id)
    return JSONResponse(
        {"connections": [_summary_dict(item) for item in summaries]},
        headers=NO_STORE_HEADERS,
    )


@router.post("/connections/{credential_id}/refresh")
def refresh_connection(
    credential_id: uuid.UUID,
    principal: Annotated[Principal, Depends(get_principal)],
    credentials: Annotated[
        YouTubeCredentialService, Depends(get_credential_service)
    ],
) -> JSONResponse:
    """Force a token refresh for one connection owned by the caller."""
    try:
        summary = credentials.refresh_connection(
            principal_id=principal.id, credential_id=credential_id
        )
    except CredentialNotFoundError:
        raise _error(
            status.HTTP_404_NOT_FOUND,
            "connection_not_found",
            "No such connection.",
        )
    except CredentialReauthenticationRequiredError:
        raise _error(
            status.HTTP_409_CONFLICT,
            "reconnect_required",
            "The connection can no longer be refreshed; reconnect the channel.",
        )
    except CredentialRefreshError:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "refresh_failed",
            "The access token could not be refreshed.",
        )
    except TokenEncryptionNotConfiguredError:
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "token_encryption_not_configured",
            "Secure token storage is not configured.",
        )
    return JSONResponse(
        {"connection": _summary_dict(summary)}, headers=NO_STORE_HEADERS
    )


@router.post("/connections/{credential_id}/disconnect")
def disconnect(
    credential_id: uuid.UUID,
    principal: Annotated[Principal, Depends(get_principal)],
    credentials: Annotated[
        YouTubeCredentialService, Depends(get_credential_service)
    ],
) -> JSONResponse:
    """Revoke at Google when possible and ALWAYS delete the local connection."""
    try:
        result = credentials.disconnect(
            principal_id=principal.id, credential_id=credential_id
        )
    except CredentialNotFoundError:
        raise _error(
            status.HTTP_404_NOT_FOUND,
            "connection_not_found",
            "No such connection.",
        )
    return JSONResponse(
        {
            "disconnected": True,
            "credential_id": str(result.credential_id),
            "remote_revoked": result.remote_revoked,
            "remote_error": result.remote_error,
        },
        headers=NO_STORE_HEADERS,
    )


__all__ = [
    "NO_STORE_HEADERS",
    "callback",
    "disconnect",
    "get_channel_identity_client",
    "get_credential_service",
    "get_oauth_workflow",
    "get_pending_authorizations",
    "list_connections",
    "refresh_connection",
    "router",
]
