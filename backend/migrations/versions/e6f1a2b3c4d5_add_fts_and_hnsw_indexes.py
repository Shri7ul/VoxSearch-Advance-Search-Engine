"""add HNSW and full-text GIN indexes for video_chunks (M1)

Revision ID: e6f1a2b3c4d5
Revises: d1f4a7b9c2e5

Additive index-only revision. It creates:

* an HNSW cosine index on ``voxsearch.video_chunks.embedding`` using
  pgvector's ``vector_cosine_ops`` (m=16, ef_construction=64), matching the
  ``<=>`` operator used by ``VideoChunkRepository.search_similar``; and
* a GIN expression index on
  ``to_tsvector(CAST('english' AS REGCONFIG), text)``, byte-for-byte the
  expression used by ``LexicalSearchRepository.search_keywords``.

No table, column, constraint or data is changed. ``downgrade()`` drops only
these two indexes.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "e6f1a2b3c4d5"
down_revision: Union[str, None] = "d1f4a7b9c2e5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "voxsearch"
TABLE = "video_chunks"

HNSW_INDEX = "ix_video_chunks_embedding_hnsw"
HNSW_OPCLASS = "vector_cosine_ops"
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64

GIN_INDEX = "ix_video_chunks_text_fts_gin"
FTS_CONFIGURATION = "english"
FTS_EXPRESSION = (
    f"to_tsvector(CAST('{FTS_CONFIGURATION}' AS REGCONFIG), text)"
)


def upgrade() -> None:
    op.create_index(
        HNSW_INDEX,
        TABLE,
        ["embedding"],
        schema=SCHEMA,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": HNSW_OPCLASS},
        postgresql_with={
            "m": HNSW_M,
            "ef_construction": HNSW_EF_CONSTRUCTION,
        },
    )
    op.create_index(
        GIN_INDEX,
        TABLE,
        [sa.text(FTS_EXPRESSION)],
        schema=SCHEMA,
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index(GIN_INDEX, table_name=TABLE, schema=SCHEMA)
    op.drop_index(HNSW_INDEX, table_name=TABLE, schema=SCHEMA)
