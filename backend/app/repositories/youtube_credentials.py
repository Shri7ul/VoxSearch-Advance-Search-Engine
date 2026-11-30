"""Repository for ``voxsearch.youtube_oauth_credentials`` (Phase 1).

The repository never commits, never decrypts, and never logs token material.
Every read is scoped by ``principal_id`` so cross-principal access is impossible
at the query level.
"""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import select

from app.db.models import Channel, YouTubeOAuthCredential
from app.repositories.base import BaseRepository


class YouTubeCredentialRepository(BaseRepository):
    """Data access for encrypted YouTube OAuth credentials."""

    def get_by_principal_and_channel(
        self, *, principal_id: str, channel_id: uuid.UUID
    ) -> YouTubeOAuthCredential | None:
        stmt = select(YouTubeOAuthCredential).where(
            YouTubeOAuthCredential.principal_id == principal_id,
            YouTubeOAuthCredential.channel_id == channel_id,
        )
        return self.session.scalars(stmt).first()

    def get_by_id_for_principal(
        self, *, credential_id: uuid.UUID, principal_id: str
    ) -> YouTubeOAuthCredential | None:
        """Fetch one credential ONLY when it belongs to ``principal_id``."""
        stmt = select(YouTubeOAuthCredential).where(
            YouTubeOAuthCredential.id == credential_id,
            YouTubeOAuthCredential.principal_id == principal_id,
        )
        return self.session.scalars(stmt).first()

    def list_for_principal(
        self, principal_id: str
    ) -> list[tuple[YouTubeOAuthCredential, Channel]]:
        """Return the principal's connections with their channel metadata."""
        stmt = (
            select(YouTubeOAuthCredential, Channel)
            .join(Channel, Channel.id == YouTubeOAuthCredential.channel_id)
            .where(YouTubeOAuthCredential.principal_id == principal_id)
            .order_by(
                YouTubeOAuthCredential.created_at.desc(),
                YouTubeOAuthCredential.id.desc(),
            )
        )
        return [(row[0], row[1]) for row in self.session.execute(stmt).all()]

    def create_credential(
        self,
        *,
        principal_id: str,
        channel_id: uuid.UUID,
        access_token_ciphertext: str,
        refresh_token_ciphertext: str | None,
        token_type: str,
        scopes: str,
        access_token_expires_at: datetime,
        encryption_key_id: str,
        last_refreshed_at: datetime | None = None,
    ) -> YouTubeOAuthCredential:
        credential = YouTubeOAuthCredential(
            principal_id=principal_id,
            channel_id=channel_id,
            access_token_ciphertext=access_token_ciphertext,
            refresh_token_ciphertext=refresh_token_ciphertext,
            token_type=token_type,
            scopes=scopes,
            access_token_expires_at=access_token_expires_at,
            encryption_key_id=encryption_key_id,
            last_refreshed_at=last_refreshed_at,
        )
        self.session.add(credential)
        self.flush()
        return credential

    def update_tokens(
        self,
        credential: YouTubeOAuthCredential,
        *,
        access_token_ciphertext: str,
        refresh_token_ciphertext: str | None,
        token_type: str,
        scopes: str,
        access_token_expires_at: datetime,
        encryption_key_id: str,
        last_refreshed_at: datetime | None,
    ) -> YouTubeOAuthCredential:
        credential.access_token_ciphertext = access_token_ciphertext
        credential.refresh_token_ciphertext = refresh_token_ciphertext
        credential.token_type = token_type
        credential.scopes = scopes
        credential.access_token_expires_at = access_token_expires_at
        credential.encryption_key_id = encryption_key_id
        credential.last_refreshed_at = last_refreshed_at
        self.flush()
        return credential

    def delete_credential(self, credential: YouTubeOAuthCredential) -> None:
        self.session.delete(credential)
        self.flush()


__all__ = ["YouTubeCredentialRepository"]
