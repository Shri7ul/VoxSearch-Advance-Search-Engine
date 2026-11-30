"""OPT-IN live transcript-indexing test against local voxsearch_test.

Requires VOXSEARCH_LIVE_EMBEDDING=1 and VOXSEARCH_LIVE_PGVECTOR=1. All rows are
rolled back at the end; zero video_chunks remain.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.db.models import Video, VideoChunk
from app.embeddings.contracts import DENSE_DIMENSION, EmbeddingConfig
from app.embeddings.query import QueryEmbeddingService
from app.services.transcript_indexing_pipeline import (
    RightsSpec,
    VideoMeta,
    index_transcript,
)
from app.services.video_chunks import VideoChunkSearchService
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

pytestmark = [pytest.mark.live_embedding, pytest.mark.live_pgvector]

VTT = """WEBVTT

00:00:00.000 --> 00:00:04.000
Backpropagation computes gradients by applying the chain rule through every layer.

00:00:04.500 --> 00:00:08.500
Gradient descent updates weights in the direction that reduces the training loss.

00:00:09.000 --> 00:00:13.000
A neural network learns by repeating these steps across many small batches.

00:00:13.500 --> 00:00:17.500
The loss measures how far the prediction is from the expected answer.
"""


def _settings() -> tuple[str, str, str]:
    if os.environ.get("VOXSEARCH_LIVE_EMBEDDING") != "1":
        pytest.skip("set VOXSEARCH_LIVE_EMBEDDING=1")
    if os.environ.get("VOXSEARCH_LIVE_PGVECTOR") != "1":
        pytest.skip("set VOXSEARCH_LIVE_PGVECTOR=1")
    python = os.environ.get("VOXSEARCH_EMBEDDING_PYTHON", "")
    model_path = os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH", "")
    db_url = os.environ.get("VOXSEARCH_TEST_DATABASE_URL", "")
    assert python and Path(python).is_file()
    assert model_path and Path(model_path).is_dir()
    url = make_url(db_url)
    print(f"TARGET host={url.host} port={url.port} db={url.database}")
    assert url.host in ("127.0.0.1", "localhost"), "HOST CHECK FAILED"
    assert url.port == 5432 and url.database == "voxsearch_test", "TARGET CHECK FAILED"
    print("HOST CHECK: localhost OK")
    return python, model_path, db_url


def test_live_transcript_indexing_round_trip() -> None:
    python, model_path, db_url = _settings()
    config = EmbeddingConfig(
        model_path=model_path, batch_size=8, max_length=256
    )
    provider = PersistentSubprocessEmbeddingProvider(
        worker_python=python,
        threads=int(os.environ.get("VOXSEARCH_LIVE_EMBEDDING_THREADS", "4")),
    )
    engine = create_engine(db_url)
    try:
        connection = engine.connect()
        outer = connection.begin()
        try:
            session = Session(
                bind=connection, join_transaction_mode="create_savepoint"
            )
            try:
                result = index_transcript(
                    session,
                    provider,
                    video_meta=VideoMeta(
                        youtube_video_id="DEMOvid9999",
                        title="DEMO indexing test",
                        channel_id="DEMOchan001",
                        channel_title="Synthetic Demo Lecture Channel",
                        duration_seconds=60,
                        language="en",
                    ),
                    rights=RightsSpec(),
                    transcript_source=VTT,
                    embedding_config=config,
                )
                print(
                    f"indexed status={result.status} segments={result.segment_count} "
                    f"chunks={result.chunk_count} embedded={result.embedded_count}"
                )
                assert result.chunk_count > 0
                vectors = session.scalars(
                    select(VideoChunk.embedding).where(
                        VideoChunk.video_id == result.video_id,
                        VideoChunk.model_id == config.model_id,
                    )
                ).all()
                assert len(vectors) == result.chunk_count
                for vector in vectors:
                    assert len(vector) == DENSE_DIMENSION
                    assert math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-3)
                query_vector = QueryEmbeddingService(
                    provider=provider, config=config
                ).embed("How does backpropagation work in neural networks?")
                hits = VideoChunkSearchService(session).search(
                    query_vector,
                    top_k=5,
                    video_id=result.video_id,
                    model_id=config.model_id,
                )
                assert hits
                print(f"top_hit={hits[0].text[:60]!r} score={hits[0].score:.6f}")
                assert "Backpropagation" in hits[0].text
            finally:
                session.close()
        finally:
            outer.rollback()
            connection.close()
        with Session(engine) as check:
            remaining = check.scalar(
                select(func.count())
                .select_from(VideoChunk)
                .join(Video, VideoChunk.video_id == Video.id)
                .where(Video.youtube_video_id == "DEMOvid9999")
            )
        print(f"leftover_video_chunks={remaining}")
        assert remaining == 0
    finally:
        provider.close()
        engine.dispose()
