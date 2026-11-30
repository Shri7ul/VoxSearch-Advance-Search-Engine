"""Offline tests for M5a hybrid retrieval, grouping and settings."""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from app.api.schemas import SearchResponse
from app.core.config import Settings
from app.repositories.lexical_search import LexicalSearchRepository
from app.services.grouped_search import group_hits
from app.services.search_orchestration import UnifiedHit


def _hit(chunk: int, video: uuid.UUID, score: float, start: int, end: int) -> UnifiedHit:
    return UnifiedHit(
        id=uuid.UUID(int=chunk + 1),
        video_id=video,
        transcript_asset_id=uuid.uuid4(),
        content_right_id=uuid.uuid4(),
        chunk_index=chunk,
        text="word " * 100,
        start_ms=start,
        end_ms=end,
        duration_ms=end - start,
        timestamp_precision="segment_level",
        word_count=100,
        boundary_reason="target_reached",
        source_segment_refs=(),
        overlap_sentence_indices=(),
        diagnostics=(),
        model_id="BAAI/bge-m3",
        youtube_video_id=f"DEMOvid{chunk:04d}",
        dense_score=score,
        fusion_score=score,
        dense_rank=1,
        lexical_rank=None,
    )


def test_or_lexical_uses_bind_parameter_and_or_operator():
    session = MagicMock()
    session.execute.return_value.all.return_value = []
    LexicalSearchRepository(session).search_any("'; DROP TABLE x; --", top_k=5)
    stmt = session.execute.call_args.args[0]
    sql = str(stmt)
    assert "to_tsquery" in sql
    assert "string_agg" in sql and "to_tsquery" in sql
    assert "'; DROP TABLE x; --" not in sql  # user text stays a bind parameter


def test_grouping_drops_overlapping_moments_and_applies_cutoff(monkeypatch):
    video = uuid.uuid4()
    hits = [
        _hit(1, video, 0.8, 0, 30000),
        _hit(2, video, 0.7, 25000, 60000),   # overlaps 5 s > 3 s -> dropped
        _hit(3, video, 0.5, 70000, 90000),   # below cutoff -> dropped
    ]
    monkeypatch.setattr(
        "app.services.grouped_search._metadata",
        lambda session, ids: {
            video: {
                "youtube_video_id": "DEMOvid0001",
                "title": "Demo",
                "channel_title": "Channel",
                "duration_seconds": 100,
                "language": "en",
            }
        },
    )
    groups = group_hits(
        MagicMock(), hits, top_k=5, max_moments_per_video=3, min_dense_score=0.6
    )
    assert len(groups) == 1
    assert len(groups[0].moments) == 1
    assert groups[0].moments[0].start_ms == 0
    assert groups[0].best_score == 0.8
    assert groups[0].thumbnail_url.endswith("/hqdefault.jpg")


def test_grouped_response_fields_are_additive_only():
    payload = SearchResponse(query="q", top_k=1, count=0, results=[]).model_dump()
    assert set(payload) >= {"query", "top_k", "count", "results"}
    assert "content_right_id" not in payload


@pytest.mark.parametrize("value", [0, 61])
def test_connect_timeout_validation(value):
    with pytest.raises(ValidationError):
        Settings(db_connect_timeout_seconds=value)


@pytest.mark.parametrize("value", [99, 3600001])
def test_statement_timeout_validation(value):
    with pytest.raises(ValidationError):
        Settings(db_statement_timeout_ms=value)
