"""OFFLINE tests for the M1 index-only Alembic revision.

The real ``upgrade()`` / ``downgrade()`` are executed through Alembic's
``MigrationContext`` with ``as_sql=True`` and a PostgreSQL dialect. No database
connection, no ``env.py`` / ``get_url()`` / ``.env`` access, and no migration is
applied anywhere by these tests.
"""
import importlib.util
from io import StringIO
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from app.repositories.lexical_search import FTS_CONFIGURATION

BACKEND_DIR = Path(__file__).resolve().parents[1]
MIGRATIONS_DIR = BACKEND_DIR / "migrations"
VERSIONS_DIR = MIGRATIONS_DIR / "versions"
REVISION = "e6f1a2b3c4d5"
PARENT = "d1f4a7b9c2e5"
PATH = VERSIONS_DIR / f"{REVISION}_add_fts_and_hnsw_indexes.py"


def load_module():
    spec = importlib.util.spec_from_file_location("m1_index_migration", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _offline_sql(direction: str) -> str:
    module = load_module()
    buf = StringIO()
    ctx = MigrationContext.configure(
        dialect_name="postgresql",
        opts={"as_sql": True, "output_buffer": buf},
    )
    module.op = Operations(ctx)
    if direction == "upgrade":
        module.upgrade()
    else:
        module.downgrade()
    return buf.getvalue()


@pytest.fixture(scope="module")
def upgrade_sql() -> str:
    return _offline_sql("upgrade")


@pytest.fixture(scope="module")
def downgrade_sql() -> str:
    return _offline_sql("downgrade")


def test_script_directory_has_single_child_of_parent() -> None:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    script = ScriptDirectory.from_config(cfg)
    assert script.get_current_head() == REVISION
    revision = script.get_revision(REVISION)
    assert revision.down_revision == PARENT


def test_migration_identifiers_and_named_constants() -> None:
    m = load_module()
    assert m.revision == REVISION
    assert m.down_revision == PARENT
    assert m.HNSW_OPCLASS == "vector_cosine_ops"
    assert m.HNSW_M == 16
    assert m.HNSW_EF_CONSTRUCTION == 64
    assert m.FTS_CONFIGURATION == FTS_CONFIGURATION


def test_upgrade_sql_creates_hnsw_cosine_index(upgrade_sql: str) -> None:
    assert (
        "CREATE INDEX ix_video_chunks_embedding_hnsw ON voxsearch.video_chunks "
        "USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64);"
    ) in upgrade_sql
    assert upgrade_sql.count("CREATE INDEX") == 2


def test_upgrade_sql_gin_expression_matches_lexical_repository(
    upgrade_sql: str,
) -> None:
    expression = (
        f"to_tsvector(CAST('{FTS_CONFIGURATION}' AS REGCONFIG), text)"
    )
    assert expression in upgrade_sql
    assert (
        "CREATE INDEX ix_video_chunks_text_fts_gin ON voxsearch.video_chunks "
        f"USING gin ({expression});"
    ) in upgrade_sql


def test_upgrade_sql_is_index_only(upgrade_sql: str) -> None:
    upper = upgrade_sql.upper()
    for forbidden in ("CREATE TABLE", "ALTER TABLE", "DROP TABLE", "INSERT", "UPDATE"):
        assert forbidden not in upper


def test_downgrade_sql_drops_only_the_two_new_indexes(downgrade_sql: str) -> None:
    assert downgrade_sql.count("DROP INDEX") == 2
    assert "DROP INDEX voxsearch.ix_video_chunks_text_fts_gin;" in downgrade_sql
    assert "DROP INDEX voxsearch.ix_video_chunks_embedding_hnsw;" in downgrade_sql
    upper = downgrade_sql.upper()
    assert "DROP TABLE" not in upper
    assert "ALTER TABLE" not in upper
