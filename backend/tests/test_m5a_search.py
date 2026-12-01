"""Offline tests for M5a hybrid retrieval, grouping and settings."""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from app.api.schemas import SearchResponse, VideoMoment
from app.core.config import Settings
from app.repositories.lexical_search import LexicalSearchRepository, LexicalSearchResult
from app.repositories.video_chunks import ChunkSearchResult
from app.services.grouped_search import group_hits
from app.services.search_orchestration import SearchOrchestrator, UnifiedHit


def _chunk(identifier: uuid.UUID, *, score: float = 0.9, chunk_index: int = 0) -> ChunkSearchResult:
    video = uuid.UUID(int=9999)
    return ChunkSearchResult(
        id=identifier,
        video_id=video,
        transcript_asset_id=uuid.UUID(int=8888),
        content_right_id=uuid.UUID(int=7777),
        chunk_index=chunk_index,
        text="synthetic chunk text",
        start_ms=0,
        end_ms=1000,
        duration_ms=1000,
        timestamp_precision="segment_level",
        word_count=3,
        boundary_reason="sentence_limit",
        source_segment_refs=(),
        overlap_sentence_indices=(),
        diagnostics=(),
        model_id="BAAI/bge-m3",
        distance=1.0 - score,
        youtube_video_id="DEMOvid0001",
    )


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


def _orchestrator(chunk: ChunkSearchResult) -> SearchOrchestrator:
    session = MagicMock()
    orchestrator = SearchOrchestrator(session, MagicMock())
    orchestrator._embedder.embed.return_value = MagicMock(values=(1.0,) + (0.0,) * 1023)
    orchestrator._dense_service.search = MagicMock(return_value=[chunk])
    return orchestrator


def test_dense_mode_fusion_score_is_none():
    chunk = _chunk(uuid.uuid4())
    hits = _orchestrator(chunk).search("query", top_k=5, mode="dense")
    assert len(hits) == 1
    assert hits[0].fusion_score is None
    assert hits[0].dense_score == pytest.approx(0.9)


def test_hybrid_mode_fusion_score_is_a_real_number():
    chunk = _chunk(uuid.uuid4())
    orchestrator = _orchestrator(chunk)
    orchestrator._lexical_service.search_any = MagicMock(
        return_value=[
            LexicalSearchResult(
                id=chunk.id,
                video_id=chunk.video_id,
                transcript_asset_id=chunk.transcript_asset_id,
                content_right_id=chunk.content_right_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                start_ms=chunk.start_ms,
                end_ms=chunk.end_ms,
                duration_ms=chunk.duration_ms,
                model_id=chunk.model_id,
                rank=0.5,
            )
        ]
    )
    orchestrator._chunk_repo = MagicMock()
    orchestrator._chunk_repo.fetch_scored.return_value = [chunk]
    hits = orchestrator.search("query", top_k=5, mode="hybrid")
    assert len(hits) == 1
    assert hits[0].fusion_score is not None
    assert hits[0].fusion_score > 0.0


def test_video_moment_serializes_absent_fusion_score_as_null():
    moment = VideoMoment(
        chunk_id=uuid.uuid4(),
        start_ms=0,
        end_ms=1000,
        jump_url="https://www.youtube.com/watch?v=DEMOvid0001&t=0s",
        snippet="snippet",
        dense_score=0.5,
    )
    assert moment.model_dump()["fusion_score"] is None
    assert VideoMoment(
        chunk_id=uuid.uuid4(),
        start_ms=0,
        end_ms=1000,
        jump_url="https://www.youtube.com/watch?v=DEMOvid0001&t=0s",
        snippet="snippet",
        dense_score=0.5,
        fusion_score=0.02,
    ).fusion_score == pytest.approx(0.02)


@pytest.mark.parametrize("value", [0, 61])
def test_connect_timeout_validation(value):
    with pytest.raises(ValidationError):
        Settings(db_connect_timeout_seconds=value)


@pytest.mark.parametrize("value", [99, 3600001])
def test_statement_timeout_validation(value):
    with pytest.raises(ValidationError):
        Settings(db_statement_timeout_ms=value)
