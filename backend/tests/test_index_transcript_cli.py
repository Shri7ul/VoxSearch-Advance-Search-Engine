"""Offline safety tests for the indexing CLI (M5b Step 4).

Every command here is either pure offline (validate/dry-run) or refused before
any connection is opened. No database is required and no network call is made.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
SCRIPT = BACKEND / "scripts" / "index_transcript.py"
FIXTURES = BACKEND / "tests" / "fixtures" / "captions"
NON_LOCAL_URL = "postgresql+psycopg://user:placeholder@db.example.invalid:5432/voxsearch_dev"


def _run(*args: str, extra_env: dict[str, str] | None = None):
    env = dict(os.environ)
    for key in (
        "DATABASE_URL",
        "VOXSEARCH_EMBEDDING_PYTHON",
        "VOXSEARCH_EMBEDDING_MODEL_PATH",
    ):
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )


def _output(result: subprocess.CompletedProcess[str]) -> str:
    return result.stdout + result.stderr


def test_validate_manifest_reports_table_and_succeeds():
    result = _run(
        "validate-manifest", "--manifest", str(FIXTURES / "manifest_synthetic.json")
    )
    assert result.returncode == 0, result.stderr
    assert "id | cues | words | est_chunks | max_tokens" in result.stdout
    assert "SYNTH000001" in result.stdout
    assert "validate_entries=2 errors=0" in result.stdout


def test_dry_run_parses_and_chunks_without_database():
    result = _run(
        "dry-run", "--manifest", str(FIXTURES / "manifest_synthetic.json")
    )
    assert result.returncode == 0, result.stderr
    assert "DRY RUN: parse and chunk only" in result.stdout
    assert "TARGET host=" not in result.stdout


def test_validate_manifest_rejects_invalid_rights_and_id():
    result = _run(
        "validate-manifest", "--manifest", str(FIXTURES / "manifest_invalid.json")
    )
    assert result.returncode != 0
    assert "unsupported rights value" in result.stdout
    assert "video_id must match" in result.stdout


def test_validate_manifest_rejects_demo_ids():
    result = _run(
        "validate-manifest", "--manifest", str(FIXTURES / "manifest_demo.json")
    )
    assert result.returncode != 0
    assert "DEMO ids are not allowed in a real manifest" in _output(result)


def test_validate_manifest_reports_a_malformed_caption_without_crashing():
    result = _run(
        "validate-manifest", "--manifest", str(FIXTURES / "manifest_empty_caption.json")
    )
    assert result.returncode != 0
    assert "SYNTH000003" in _output(result)
    assert "CaptionParseError: no usable cues found" in _output(result)
    assert "Traceback" not in _output(result)


def test_index_command_cannot_bypass_attestation_for_a_real_video():
    result = _run(
        "index",
        "--file",
        str(FIXTURES / "studio_clean.vtt"),
        "--video-id",
        "SYNTH000001",
        "--title",
        "Synthetic fixture lesson",
        "--channel-id",
        "SYNTHCHAN01",
        "--channel-title",
        "Synthetic Fixture Channel",
        "--duration-seconds",
        "20",
    )
    assert result.returncode != 0
    assert "rights_note is required for real videos" in _output(result)
    assert "TARGET host=" not in result.stdout


def test_delete_video_refuses_demo_without_allow_demo():
    result = _run("delete-video", "--youtube-video-id", "DEMOvid0001", "--yes")
    assert result.returncode != 0
    assert "REFUSED: DEMO ids need --allow-demo" in _output(result)


def test_delete_video_refuses_non_local_database():
    result = _run(
        "delete-video",
        "--youtube-video-id",
        "SYNTH000001",
        "--yes",
        extra_env={"DATABASE_URL": NON_LOCAL_URL},
    )
    assert result.returncode != 0
    assert "REFUSED: database host is not local" in _output(result)
    assert "placeholder" not in _output(result)


def test_index_manifest_refuses_real_video_without_attestation_before_db():
    result = _run(
        "index-manifest", "--manifest", str(FIXTURES / "manifest_no_attest.json")
    )
    assert result.returncode != 0
    assert "REFUSED: rights attestation required" in _output(result)
    assert "TARGET host=" not in result.stdout


def test_index_manifest_prints_attestation_then_refuses_non_local_host():
    result = _run(
        "index-manifest",
        "--manifest",
        str(FIXTURES / "manifest_synthetic.json"),
        extra_env={"DATABASE_URL": NON_LOCAL_URL},
    )
    assert result.returncode != 0
    assert "RIGHTS ATTESTATION video=SYNTH000001" in result.stdout
    assert "RIGHTS ATTESTATION video=SYNTH000002" in result.stdout
    assert "REFUSED: database host is not local" in _output(result)


def test_list_videos_refuses_non_local_database():
    result = _run(
        "list-videos", extra_env={"DATABASE_URL": NON_LOCAL_URL}
    )
    assert result.returncode != 0
    assert "REFUSED: database host is not local" in _output(result)
