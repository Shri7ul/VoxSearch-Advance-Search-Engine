"""Offline tests for the Phase 1 ``youtube_oauth_credentials`` migration.

The real ``upgrade()`` / ``downgrade()`` functions are executed through Alembic's
``MigrationContext`` in ``as_sql=True`` mode with the PostgreSQL dialect. No
database connection, no ``.env`` access, and no migration is applied.
"""
from __future__ import annotations

import importlib.util
import re
from collections import Counter
from io import StringIO
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from app.db.models import (
    FK_YOUTUBE_CREDENTIALS_CHANNEL,
    IX_YOUTUBE_CREDENTIALS_CHANNEL,
    SCHEMA,
    UQ_YOUTUBE_CREDENTIALS_PRINCIPAL_CHANNEL,
    Base,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
VERSIONS_DIR = BACKEND_DIR / "migrations" / "versions"
PHASE1_REVISION = "d1f4a7b9c2e5"
M1_REVISION = "e6f1a2b3c4d5"
GOAL16_REVISION = "c9d4f1a6b2e3"
PHASE1_FILENAME = f"{PHASE1_REVISION}_phase1_youtube_oauth_credentials.py"

EXPECTED_COLUMNS = {
    "id",
    "principal_id",
    "channel_id",
    "access_token_ciphertext",
    "refresh_token_ciphertext",
    "token_type",
    "scopes",
    "access_token_expires_at",
    "encryption_key_id",
    "last_refreshed_at",
    "created_at",
    "updated_at",
}


def load_module():
    path = VERSIONS_DIR / PHASE1_FILENAME
    spec = importlib.util.spec_from_file_location("phase1_migration", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bodies() -> tuple[str, str, str]:
    src = (VERSIONS_DIR / PHASE1_FILENAME).read_text(encoding="utf-8")
    upgrade_src = src.split("def upgrade()")[1].split("def downgrade()")[0]
    downgrade_src = src.split("def downgrade()")[1]
    return src, upgrade_src, downgrade_src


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


# --- revision / history ----------------------------------------------------

def test_revision_identity() -> None:
    module = load_module()
    assert module.revision == PHASE1_REVISION
    assert module.down_revision == GOAL16_REVISION
    assert callable(module.upgrade)
    assert callable(module.downgrade)


def test_m1_is_the_single_head_after_phase1() -> None:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    script = ScriptDirectory.from_config(cfg)
    assert script.get_heads() == [M1_REVISION]
    assert script.get_revision(PHASE1_REVISION).down_revision == GOAL16_REVISION
    assert script.get_revision(PHASE1_REVISION).is_head is False
    assert script.get_revision(M1_REVISION).down_revision == PHASE1_REVISION
    assert script.get_revision(M1_REVISION).is_head is True
    assert script.get_revision(GOAL16_REVISION).is_head is False


# --- upgrade ---------------------------------------------------------------

def test_upgrade_creates_exactly_one_table(upgrade_sql: str) -> None:
    assert f"CREATE TABLE {SCHEMA}.youtube_oauth_credentials" in upgrade_sql
    assert upgrade_sql.count("CREATE TABLE") == 1
    for column in EXPECTED_COLUMNS:
        assert column in upgrade_sql


def test_upgrade_creates_the_channel_index(upgrade_sql: str) -> None:
    assert (
        f"CREATE INDEX {IX_YOUTUBE_CREDENTIALS_CHANNEL}" in upgrade_sql
    )
    assert (
        f"ON {SCHEMA}.youtube_oauth_credentials (channel_id)" in upgrade_sql
    )


def test_upgrade_declares_constraints(upgrade_sql: str) -> None:
    assert UQ_YOUTUBE_CREDENTIALS_PRINCIPAL_CHANNEL in upgrade_sql
    assert FK_YOUTUBE_CREDENTIALS_CHANNEL in upgrade_sql
    assert "ON DELETE CASCADE" in upgrade_sql
    assert "ck_youtube_oauth_credentials_principal_nonblank" in upgrade_sql
    assert "ck_youtube_oauth_credentials_scopes_nonblank" in upgrade_sql
    assert "ck_youtube_oauth_credentials_key_id_nonblank" in upgrade_sql


def test_upgrade_is_additive_and_ddl_only() -> None:
    _, upgrade_src, _ = bodies()
    ops = Counter(re.findall(r"op\.(\w+)\(", upgrade_src))
    assert ops == {"create_table": 1, "create_index": 1}
    forbidden = (
        "op.drop_", "op.alter_", "op.execute", "op.bulk_insert",
        "INSERT ", "UPDATE ", "DELETE ",
    )
    for token in forbidden:
        assert token not in upgrade_src


def test_upgrade_matches_model_columns() -> None:
    table = Base.metadata.tables[f"{SCHEMA}.youtube_oauth_credentials"]
    assert set(table.columns.keys()) == EXPECTED_COLUMNS


# --- downgrade -------------------------------------------------------------

def test_downgrade_drops_only_the_phase1_objects(downgrade_sql: str) -> None:
    assert f"DROP INDEX {SCHEMA}.{IX_YOUTUBE_CREDENTIALS_CHANNEL}" in downgrade_sql
    assert f"DROP TABLE {SCHEMA}.youtube_oauth_credentials" in downgrade_sql
    assert downgrade_sql.count("DROP TABLE") == 1
    assert downgrade_sql.count("DROP INDEX") == 1


def test_downgrade_touches_no_other_table() -> None:
    _, _, downgrade_src = bodies()
    other_tables = (
        "channels",
        "videos",
        "content_rights",
        "transcript_assets",
        "transcript_segments",
        "source_audio_assets",
        "transcript_alignment_runs",
        "transcript_words",
        "video_chunks",
    )
    for name in other_tables:
        assert f'"{name}"' not in downgrade_src


# --- secrets ---------------------------------------------------------------

def test_migration_contains_no_credentials_or_env_access() -> None:
    src, _, _ = bodies()
    for forbidden in (
        "SUPABASE_", "password=", "postgresql://", "postgres://", "get_url",
        "os.environ", "dotenv",
    ):
        assert forbidden.lower() not in src.lower()
