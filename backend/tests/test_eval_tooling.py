"""Offline tests for the real-query eval tooling (M5b Step 5)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]

from scripts.eval_search import filter_queries
from scripts.eval_template import build_skeleton, format_mmss, outline_snippet


def test_filter_queries_selects_real_demo_or_all():
    queries = [
        {"id": "demo", "expected_video_ids": ["DEMOvid0001"]},
        {"id": "real", "expected_video_ids": ["abcdefghijk"]},
        {"id": "negative", "expected_video_ids": []},
    ]
    assert [q["id"] for q in filter_queries(queries, "all")] == [
        "demo",
        "real",
        "negative",
    ]
    assert [q["id"] for q in filter_queries(queries, "demo")] == ["demo", "negative"]
    assert [q["id"] for q in filter_queries(queries, "real")] == ["real", "negative"]


def test_filter_queries_rejects_mixed_sets_unless_all():
    mixed = {"id": "mixed", "expected_video_ids": ["DEMOvid0001", "abcdefghijk"]}
    assert filter_queries([mixed], "all") == [mixed]
    assert filter_queries([mixed], "real") == []
    assert filter_queries([mixed], "demo") == []


def test_eval_template_formats_outline_and_skeleton():
    outline = [
        {"video_id": "abcdefghijk", "title": "Real", "chunk_index": 3, "start_s": 61.5, "end_s": 125.0},
        {"video_id": "lmnopqrstuv", "title": "Other", "chunk_index": 0, "start_s": 0.0, "end_s": 4.0},
    ]
    skeleton = build_skeleton(outline)
    assert skeleton[0] == {
        "id": "real-01",
        "kind": "owner-labeled",
        "query": "",
        "expected_video_ids": ["abcdefghijk"],
        "expected_window": {"start": 61.5, "end": 125.0},
    }
    assert skeleton[1]["id"] == "real-02"
    assert format_mmss(61_500) == "1:01"
    assert format_mmss(59_999) == "0:59"


def test_outline_snippet_is_bounded_and_collapses_whitespace():
    text = "  multiple   spaces\nand a newline " + "x" * 100
    snippet = outline_snippet(text)
    assert len(snippet) == 60
    assert "  " not in snippet
    assert "\n" not in snippet


def test_eval_search_refuses_non_local_host_before_embedding():
    query_file = BACKEND.parent / "eval" / "queries.json"
    env = dict(os.environ)
    for key in ("VOXSEARCH_EMBEDDING_PYTHON", "VOXSEARCH_EMBEDDING_MODEL_PATH"):
        env.pop(key, None)
    env["DATABASE_URL"] = (
        "postgresql+psycopg://u:p@db.example.invalid:5432/voxsearch_dev"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(BACKEND / "scripts" / "eval_search.py"),
            "--queries",
            str(query_file),
            "--videos",
            "real",
        ],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "REFUSED: database host is not local" in output
