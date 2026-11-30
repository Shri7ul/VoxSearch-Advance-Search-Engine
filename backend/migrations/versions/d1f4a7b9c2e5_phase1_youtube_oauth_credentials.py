"""add Phase 1 youtube_oauth_credentials table (encrypted tokens)

Revision ID: d1f4a7b9c2e5
Revises: c9d4f1a6b2e3
Create Date: 2026-11-25 00:00:00.000000

Phase 1 - production YouTube integration. Adds ONE additive table,
``voxsearch.youtube_oauth_credentials``, that persists the encrypted OAuth
material for one (principal, channel) connection.

Safety properties
-----------------
* DDL-only and additive. ``upgrade()`` creates exactly one table plus one
  index; no INSERT/UPDATE/DELETE, no backfill, no alteration or drop of any
  pre-existing object.
* All objects live in the dedicated ``voxsearch`` schema.
* Token columns store ONLY authenticated ciphertext. The application refuses
  to write plaintext (see ``app.security.token_cipher``).
* ``downgrade()`` drops ONLY the table created by ``upgrade()``.

NOTE: this migration MUST NOT be applied without explicit approval. It has been
verified offline only (metadata parity + SQL rendering); no local PostgreSQL is
available in this environment, so real-DB execution is NOT VERIFIED.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "d1f4a7b9c2e5"
down_revision: Union[str, None] = "c9d4f1a6b2e3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "voxsearch"

UQ_YOUTUBE_CREDENTIALS_PRINCIPAL_CHANNEL = (
    "uq_youtube_oauth_credentials_principal_channel"
)
FK_YOUTUBE_CREDENTIALS_CHANNEL = "fk_youtube_oauth_credentials_channel_id_channels"
IX_YOUTUBE_CREDENTIALS_CHANNEL = "ix_youtube_oauth_credentials_channel_id"


def upgrade() -> None:
    op.create_table(
        "youtube_oauth_credentials",
        sa.Column(
            "id", sa.Uuid(), primary_key=True, nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("principal_id", sa.String(128), nullable=False),
        sa.Column(
            "channel_id", sa.Uuid(),
            sa.ForeignKey(
                "voxsearch.channels.id",
                name=FK_YOUTUBE_CREDENTIALS_CHANNEL,
                ondelete="CASCADE",
            ),
            nullable=False,
        ),
        sa.Column("access_token_ciphertext", sa.Text(), nullable=False),
        sa.Column("refresh_token_ciphertext", sa.Text(), nullable=True),
        sa.Column(
            "token_type", sa.String(32), nullable=False,
            server_default=sa.text("'Bearer'"),
        ),
        sa.Column("scopes", sa.Text(), nullable=False),
        sa.Column(
            "access_token_expires_at", sa.DateTime(timezone=True), nullable=False
        ),
        sa.Column("encryption_key_id", sa.String(32), nullable=False),
        sa.Column(
            "last_refreshed_at", sa.DateTime(timezone=True), nullable=True
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "principal_id", "channel_id",
            name=UQ_YOUTUBE_CREDENTIALS_PRINCIPAL_CHANNEL,
        ),
        sa.CheckConstraint(
            "length(btrim(principal_id)) > 0",
            name="ck_youtube_oauth_credentials_principal_nonblank",
        ),
        sa.CheckConstraint(
            "length(btrim(scopes)) > 0",
            name="ck_youtube_oauth_credentials_scopes_nonblank",
        ),
        sa.CheckConstraint(
            "length(btrim(encryption_key_id)) > 0",
            name="ck_youtube_oauth_credentials_key_id_nonblank",
        ),
        schema=SCHEMA,
    )
    op.create_index(
        IX_YOUTUBE_CREDENTIALS_CHANNEL,
        "youtube_oauth_credentials",
        ["channel_id"],
        unique=False,
        schema=SCHEMA,
    )


def downgrade() -> None:
    """Drop ONLY the Phase 1 table. NEVER run against the live database."""
    op.drop_index(
        IX_YOUTUBE_CREDENTIALS_CHANNEL,
        table_name="youtube_oauth_credentials",
        schema=SCHEMA,
    )
    op.drop_table("youtube_oauth_credentials", schema=SCHEMA)
