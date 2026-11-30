"""OPT-IN live PostgreSQL + pgvector integration tests for Goal 16/17.

These tests are SKIPPED BY DEFAULT. They run only when the operator sets
``VOXSEARCH_LIVE_PGVECTOR=1`` and supplies ``VOXSEARCH_TEST_DATABASE_URL``
pointing at a disposable local database. They never read ``.env``, never print
the URL or any credential, and never connect to a non-local target.

Each test creates its own parent rows (channel/video/right/asset) because the
real ``voxsearch.video_chunks`` table has composite foreign keys, then rolls
the whole transaction back so the disposable database is left unchanged.
"""
import math
import os
import uuid

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from app.db.models import Channel, ContentRight, TranscriptAsset, Video, VideoChunk
from app.db.types import DEFAULT_DIM
from app.repositories.video_chunks import VideoChunkRepository

pytestmark = pytest.mark.live_pgvector

_ENABLED = os.environ.get("VOXSEARCH_LIVE_PGVECTOR") == "1"


def _require_live_db() -> str:
    if not _ENABLED:
        pytest.skip(
            "live pgvector NOT VERIFIED here: set VOXSEARCH_LIVE_PGVECTOR=1 and "
            "VOXSEARCH_TEST_DATABASE_URL to opt in."
        )
    url = os.environ.get("VOXSEARCH_TEST_DATABASE_URL")
    if not url:
        pytest.skip(
            "VOXSEARCH_TEST_DATABASE_URL not supplied by operator; "
            "never reading .env or any credential source."
        )
    return url


def _vector(*components: float) -> tuple[float, ...]:
    """Return a 1024-dim vector with the given leading components."""
    if len(components) > DEFAULT_DIM:
        raise ValueError("too many components")
    return components + (0.0,) * (DEFAULT_DIM - len(components))


def _row(aid: uuid.UUID, vid: uuid.UUID, rid: uuid.UUID, vector) -> dict:
    return {
        "id": uuid.uuid4(),
        "video_id": vid,
        "transcript_asset_id": aid,
        "content_right_id": rid,
        "chunk_index": 0,
        "text": "live smoke",
        "start_ms": 0,
        "end_ms": 1000,
        "duration_ms": 1000,
        "timestamp_precision": "segment_level",
        "word_count": 2,
        "boundary_reason": "sentence_limit",
        "source_segment_refs": [],
        "overlap_sentence_indices": [],
        "diagnostics": [],
        "model_id": "BAAI/bge-m3",
        "embedding": vector,
    }


def _seed_parents(
    session: Session, vid: uuid.UUID, aid: uuid.UUID, rid: uuid.UUID
) -> uuid.UUID:
    """Insert the parent rows required by video_chunks' composite FKs."""
    channel_id = uuid.uuid4()
    # Flush parent-first: the ORM unit-of-work does not reliably order these
    # schema-qualified composite FKs on a single flush.
    session.add(
        Channel(
            id=channel_id,
            youtube_channel_id=f"live-{channel_id}",
            title="live test channel",
        )
    )
    session.flush()
    session.add(
        Video(
            id=vid,
            channel_id=channel_id,
            youtube_video_id=f"live-{vid}",
            title="live test video",
            duration_seconds=60,
        )
    )
    session.flush()
    session.add(
        ContentRight(
            id=rid,
            video_id=vid,
            authorization_type="creator_permission",
            authorization_reference="live-test",
            status="active",
        )
    )
    session.flush()
    session.add(
        TranscriptAsset(
            id=aid,
            video_id=vid,
            content_right_id=rid,
            source_type="youtube_captions",
            language="en",
            status="ready",
        )
    )
    session.flush()
    return channel_id


def test_live_pgvector_insert_roundtrip_and_idempotent_upsert() -> None:
    """Real-DB insert + idempotent upsert; proves the 1024-dim CAST bind path."""
    url = _require_live_db()
    engine = create_engine(url)
    try:
        unit_a = _vector(1.0)
        unit_b = _vector(0.0, 1.0)
        aid, vid, rid = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

        with Session(engine) as session:
            _seed_parents(session, vid, aid, rid)
            repo = VideoChunkRepository(session)

            repo.upsert_batch([_row(aid, vid, rid, unit_a)])
            session.flush()

            # (1) valid 1024-dim vector round-trips, L2 norm preserved.
            stored = session.execute(
                select(VideoChunk.embedding).where(
                    VideoChunk.transcript_asset_id == aid
                )
            ).scalar_one()
            assert len(stored) == DEFAULT_DIM
            assert math.isclose(math.hypot(*stored), 1.0, abs_tol=1e-3)

            # (2) repeated insertion of the same key refreshes, never duplicates.
            repo.upsert_batch([_row(aid, vid, rid, unit_b)])
            session.flush()

            count = session.execute(
                select(func.count()).select_from(VideoChunk).where(
                    VideoChunk.transcript_asset_id == aid
                )
            ).scalar_one()
            assert count == 1
            stored = session.execute(
                select(VideoChunk.embedding).where(
                    VideoChunk.transcript_asset_id == aid
                )
            ).scalar_one()
            assert stored[1] == pytest.approx(1.0)
            session.rollback()
    finally:
        engine.dispose()


def test_live_pgvector_cosine_similarity_search() -> None:
    """Real-DB ``<=>`` ordering and filtering by video_id."""
    url = _require_live_db()
    engine = create_engine(url)
    try:
        unit_target = _vector(1.0)
        unit_orthogonal = _vector(0.0, 1.0)
        aid, vid, rid = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

        row_target = _row(aid, vid, rid, unit_target)
        row_target["chunk_index"] = 0
        row_target["text"] = "target chunk"

        row_ortho = _row(aid, vid, rid, unit_orthogonal)
        row_ortho["chunk_index"] = 1
        row_ortho["text"] = "orthogonal chunk"

        with Session(engine) as session:
            _seed_parents(session, vid, aid, rid)
            repo = VideoChunkRepository(session)
            repo.upsert_batch([row_target, row_ortho])
            session.flush()

            results = repo.search_similar(unit_target, top_k=5, video_id=vid)
            assert len(results) == 2
            assert results[0].text == "target chunk"
            assert results[0].distance == pytest.approx(0.0, abs=1e-4)
            assert results[1].text == "orthogonal chunk"
            assert results[1].distance == pytest.approx(1.0, abs=1e-4)
            session.rollback()
    finally:
        engine.dispose()


def test_live_pgvector_cosine_ordering_five_unit_vectors() -> None:
    """Five known unit vectors: exact ``<=>`` order, distances and score."""
    url = _require_live_db()
    engine = create_engine(url)
    try:
        half = math.sqrt(0.5)
        target = _vector(1.0)
        specs = [
            ("e1", _vector(1.0)),
            ("diag45", _vector(half, half)),
            ("e2", _vector(0.0, 1.0)),
            ("diag135", _vector(-half, half)),
            ("neg_e1", _vector(-1.0)),
        ]
        expected_distances = [0.0, 1.0 - half, 1.0, 1.0 + half, 2.0]
        aid, vid, rid = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

        with Session(engine) as session:
            _seed_parents(session, vid, aid, rid)
            rows = []
            for index, (name, vector) in enumerate(specs):
                row = _row(aid, vid, rid, vector)
                row["chunk_index"] = index
                row["text"] = name
                rows.append(row)

            repo = VideoChunkRepository(session)
            repo.upsert_batch(rows)
            session.flush()

            results = repo.search_similar(target, top_k=5, video_id=vid)
            assert [r.text for r in results] == [name for name, _ in specs]
            for result, expected in zip(results, expected_distances):
                assert result.distance == pytest.approx(expected, abs=1e-4)
                assert result.score == pytest.approx(1.0 - expected, abs=1e-4)
            session.rollback()
    finally:
        engine.dispose()
