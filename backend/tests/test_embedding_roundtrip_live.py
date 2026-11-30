"""OPT-IN live semantic round-trip: real BGE-M3 + real pgvector (M2).

Requires BOTH ``VOXSEARCH_LIVE_EMBEDDING=1`` and ``VOXSEARCH_LIVE_PGVECTOR=1``,
operator-supplied embedding interpreter/model path, and a localhost
``VOXSEARCH_TEST_DATABASE_URL`` pointing at ``voxsearch_test``. No network,
no download, no permanent rows.
"""
from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.db.models import VideoChunk
from app.embeddings import EmbeddingConfig, generate_embeddings
from app.embeddings.query import QueryEmbeddingService
from app.services import video_chunks as persistence_module
from app.services.video_chunks import (
    VideoChunkPersistenceService,
    VideoChunkSearchService,
)
from app.transcripts.chunking import Chunk
from app.transcripts.sentence_segmentation import TimestampPrecision
from embedding_worker.client import SubprocessEmbeddingProvider
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider
from test_video_chunks_live_pgvector import _seed_parents

pytestmark = [pytest.mark.live_embedding, pytest.mark.live_pgvector]


def _live_settings() -> tuple[str, str, str]:
    if os.environ.get("VOXSEARCH_LIVE_EMBEDDING") != "1":
        pytest.skip("set VOXSEARCH_LIVE_EMBEDDING=1")
    if os.environ.get("VOXSEARCH_LIVE_PGVECTOR") != "1":
        pytest.skip("set VOXSEARCH_LIVE_PGVECTOR=1")
    python = os.environ.get("VOXSEARCH_EMBEDDING_PYTHON", "")
    model_path = os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH", "")
    db_url = os.environ.get("VOXSEARCH_TEST_DATABASE_URL", "")
    assert python and Path(python).is_file(), "embedding interpreter not found"
    assert model_path and Path(model_path).is_dir(), "model snapshot not found"
    url = make_url(db_url)
    print(f"TARGET host={url.host} port={url.port} db={url.database}")
    assert url.host in ("127.0.0.1", "localhost"), "HOST CHECK FAILED"
    assert url.port == 5432 and url.database == "voxsearch_test", "TARGET CHECK FAILED"
    print("HOST CHECK: localhost OK")
    return python, model_path, db_url


@contextmanager
def _flush_only(session: Session):
    """Test-only transaction stand-in: service runs, nothing is committed."""
    try:
        yield
        session.flush()
    except Exception:
        session.rollback()
        raise


def _chunk(index: int, text: str, *, vid, aid, rid) -> Chunk:
    return Chunk(
        index=index,
        text=text,
        sentences=(),
        start_ms=index * 1000,
        end_ms=index * 1000 + 1000,
        duration_ms=1000,
        timestamp_precision=TimestampPrecision.SEGMENT_LEVEL,
        word_count=len(text.split()),
        evidence_start=0,
        source_segment_refs=(),
        boundary_reason="sentence_limit",
        diagnostics=(),
        overlap_sentence_indices=(),
        video_id=vid,
        transcript_asset_id=aid,
        content_right_id=rid,
    )


def test_live_semantic_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    python, model_path, db_url = _live_settings()
    config = EmbeddingConfig(model_path=model_path, batch_size=8, max_length=256)
    persistent = (
        os.environ.get("VOXSEARCH_LIVE_EMBEDDING_PROVIDER") == "persistent"
    )
    if persistent:
        provider = PersistentSubprocessEmbeddingProvider(
            worker_python=python,
            threads=int(os.environ.get("VOXSEARCH_LIVE_EMBEDDING_THREADS", "4")),
        )
    else:
        provider = SubprocessEmbeddingProvider(
            worker_python=python, timeout_seconds=300.0
        )

    backprop = (
        "Backpropagation computes the gradient of the loss with respect to each "
        "weight by applying the chain rule from the output layer back to the "
        "input layer."
    )
    passages = [
        backprop,
        "Gradient descent updates model weights by moving them opposite to the "
        "gradient of the loss function.",
        "A neural network is made of layers of neurons that apply learned "
        "linear transformations and nonlinear activations.",
        "To bake sourdough bread you need a healthy starter, flour, water and salt.",
        "The quarterback threw a long pass in the final minute of the game.",
        "Photosynthesis converts sunlight, water and carbon dioxide into glucose "
        "and oxygen.",
    ]
    query = "How does backpropagation work in neural networks?"

    engine = create_engine(db_url)
    try:
        aid, vid, rid = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        with Session(engine) as session:
            _seed_parents(session, vid, aid, rid)

            embeddings = generate_embeddings(passages, provider, config=config)
            chunks = [
                _chunk(i, text, vid=vid, aid=aid, rid=rid)
                for i, text in enumerate(passages)
            ]
            monkeypatch.setattr(persistence_module, "transaction", _flush_only)
            assert (
                VideoChunkPersistenceService(session).persist(chunks, embeddings) == 6
            )

            if persistent:
                embedder = QueryEmbeddingService(provider=provider, config=config)
            else:
                embedder = QueryEmbeddingService(
                    worker_python=python, config=config
                )
            query_vector = embedder.embed(query)
            results = VideoChunkSearchService(session).search(
                query_vector, top_k=6, video_id=vid
            )
            assert len(results) == 6
            print(f"top_hit={results[0].text!r}")
            for result in results:
                print(
                    f"distance={result.distance:.6f} "
                    f"score={result.score:.6f} text={result.text[:42]!r}"
                )
                assert result.score == 1.0 - result.distance
            assert results[0].text == backprop
            session.rollback()
    finally:
        engine.dispose()
        if persistent:
            provider.close()

    check_engine = create_engine(db_url)
    try:
        with Session(check_engine) as session:
            remaining = session.execute(
                select(func.count()).select_from(VideoChunk)
            ).scalar_one()
        print(f"leftover_video_chunks={remaining}")
        assert remaining == 0
    finally:
        check_engine.dispose()
