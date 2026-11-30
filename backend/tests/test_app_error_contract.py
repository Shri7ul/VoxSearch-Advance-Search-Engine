"""Offline tests for API error JSON and UI-required response fields."""
from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.api.schemas import SearchHit
from app.api.search import get_vector_retrieval_service
from app.main import app


def test_database_error_returns_clean_503_json():
    def boom():
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    app.dependency_overrides[get_vector_retrieval_service] = boom
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/search", json={"query": "hello", "top_k": 1}
            )
        assert response.status_code == 503
        assert response.json() == {"detail": "Search is temporarily unavailable."}
        assert "postgresql" not in response.text.lower()
    finally:
        app.dependency_overrides.pop(get_vector_retrieval_service, None)


def test_search_hit_exposes_youtube_video_id_for_jump_link():
    hit = SearchHit(
        id="11111111-1111-1111-1111-111111111111",
        video_id="22222222-2222-2222-2222-222222222222",
        transcript_asset_id="33333333-3333-3333-3333-333333333333",
        content_right_id="44444444-4444-4444-4444-444444444444",
        chunk_index=0,
        text="example",
        start_ms=1500,
        end_ms=4500,
        duration_ms=3000,
        timestamp_precision="segment_level",
        word_count=1,
        boundary_reason="target_reached",
        source_segment_refs=[],
        overlap_sentence_indices=[],
        diagnostics=[],
        model_id="BAAI/bge-m3",
        youtube_video_id="DEMOvid0001",
        distance=0.25,
        score=0.75,
    )
    assert hit.youtube_video_id == "DEMOvid0001"
    assert hit.model_dump()["youtube_video_id"] == "DEMOvid0001"
