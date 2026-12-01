"""Offline tests for the M3 transcript indexing pipeline and CLI."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.orm import Session

from app.db.models import (
    Channel,
    ContentRight,
    TranscriptAsset,
    TranscriptSegment,
    Video,
    VideoChunk,
)
from app.embeddings.contracts import EmbeddingConfig, EmbeddingInferenceError
from app.services import ContentRightsNotEligibleError
from app.services.transcript_indexing_pipeline import (
    MAX_CHUNK_WORDS,
    RightsSpec,
    VideoMeta,
    index_transcript,
)
from app.workers.indexing import IndexingAutomationError

META = VideoMeta(
    youtube_video_id="DEMOvid0001",
    title="DEMO lecture",
    channel_id="DEMOchan001",
    channel_title="Synthetic Demo Lecture Channel",
    duration_seconds=90,
)
CONFIG = EmbeddingConfig(batch_size=8, max_length=256)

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


class FakeEmbedder:
    def __init__(self, fail_after: int | None = None) -> None:
        self.calls = 0
        self.fail_after = fail_after

    def close(self) -> None:
        return None

    def embed(self, texts, *, config):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise IndexingAutomationError("simulated embedding failure")
        return [[1.0] + [0.0] * 1023 for _ in texts]


@pytest.fixture
def engine(tmp_path_factory):
    directory = tmp_path_factory.mktemp("db")
    path = directory / "main.sqlite"
    schema_path = directory / "voxsearch.sqlite"
    created = create_engine(f"sqlite:///{path}")

    @event.listens_for(created, "connect")
    def _attach(dbapi_connection, _record):
        dbapi_connection.create_function(
            "btrim", 1, lambda value: value.strip() if isinstance(value, str) else value
        )
        dbapi_connection.execute(
            f"ATTACH DATABASE '{schema_path.as_posix()}' AS voxsearch"
        )

    with created.connect() as connection:
        tables = [
            Channel.__table__,
            Video.__table__,
            ContentRight.__table__,
            TranscriptAsset.__table__,
            TranscriptSegment.__table__,
            VideoChunk.__table__,
        ]
        from app.db.models import Base

        Base.metadata.create_all(connection, tables=tables)
    yield created
    created.dispose()


def _chunks(session: Session) -> int:
    return int(session.scalar(select(func.count()).select_from(VideoChunk)) or 0)


def test_happy_path_counts(engine):
    with Session(engine) as session:
        result = index_transcript(
            session, FakeEmbedder(), video_meta=META, rights=RightsSpec(),
            transcript_source=VTT, embedding_config=CONFIG,
        )
        assert result.status == "indexed"
        assert result.segment_count == 4
        assert result.chunk_count == result.embedded_count > 0
        assert _chunks(session) == result.chunk_count


def test_idempotent_rerun(engine):
    with Session(engine) as session:
        first = index_transcript(
            session, FakeEmbedder(), video_meta=META, rights=RightsSpec(),
            transcript_source=VTT, embedding_config=CONFIG,
        )
        second = index_transcript(
            session, FakeEmbedder(), video_meta=META, rights=RightsSpec(),
            transcript_source=VTT, embedding_config=CONFIG,
        )
        assert second.status == "unchanged"
        assert second.skipped_as_unchanged == first.chunk_count
        assert _chunks(session) == first.chunk_count


def test_changed_text_replaces_stale_chunks(engine):
    with Session(engine) as session:
        first = index_transcript(
            session, FakeEmbedder(), video_meta=META, rights=RightsSpec(),
            transcript_source=VTT, embedding_config=CONFIG,
        )
        changed = VTT.replace("training loss", "modified training objective")
        second = index_transcript(
            session, FakeEmbedder(), video_meta=META, rights=RightsSpec(),
            transcript_source=changed, embedding_config=CONFIG,
        )
        assert second.status == "indexed"
        assert second.asset_id != first.asset_id
        stale = session.scalar(
            select(func.count())
            .select_from(VideoChunk)
            .where(VideoChunk.transcript_asset_id == first.asset_id)
        )
        assert stale == 0
        assert _chunks(session) == second.chunk_count


def test_embedding_failure_rolls_back_everything(engine):
    with Session(engine) as session:
        with pytest.raises(EmbeddingInferenceError):
            index_transcript(
                session,
                FakeEmbedder(fail_after=0),
                video_meta=META,
                rights=RightsSpec(),
                transcript_source=VTT,
                embedding_config=CONFIG,
            )
        session.rollback()
        assert _chunks(session) == 0
        assert session.scalar(
            select(func.count())
            .select_from(Video)
            .where(Video.youtube_video_id == META.youtube_video_id)
        ) == 0


def test_chunk_word_budget(engine):
    long_vtt = "\n".join(
        ["WEBVTT", ""]
        + [
            part
            for i in range(20)
            for part in (
                f"{i * 4 // 60:02d}:{i * 4 % 60:02d}.000 --> "
                f"{(i * 4 + 4) // 60:02d}:{(i * 4 + 4) % 60:02d}.000",
                " ".join(["term"] * 20),
                "",
            )
        ]
    )
    with Session(engine) as session:
        result = index_transcript(
            session, FakeEmbedder(), video_meta=META, rights=RightsSpec(),
            transcript_source=long_vtt, embedding_config=CONFIG,
        )
        words = session.scalars(
            select(VideoChunk.word_count).where(
                VideoChunk.video_id == result.video_id
            )
        ).all()
        assert words
        assert max(words) <= MAX_CHUNK_WORDS


def test_gap_and_overlap_are_preserved(engine):
    vtt = """WEBVTT

00:00:00.000 --> 00:00:04.000
First clause about gradient based learning.

00:00:08.000 --> 00:00:12.000
Second clause starts after a deliberate gap.

00:00:11.500 --> 00:00:16.000
Third clause overlaps the previous window slightly.
"""
    with Session(engine) as session:
        result = index_transcript(
            session, FakeEmbedder(), video_meta=META, rights=RightsSpec(),
            transcript_source=vtt, embedding_config=CONFIG,
        )
        assert result.segment_count == 3
        assert result.chunk_count > 0


def test_empty_transcript_rejected(engine):
    with Session(engine) as session:
        with pytest.raises(Exception):
            index_transcript(
                session, FakeEmbedder(), video_meta=META, rights=RightsSpec(),
                transcript_source="WEBVTT\n\n", embedding_config=CONFIG,
            )


def test_rights_ineligible_rejected(engine):
    with Session(engine) as session:
        with pytest.raises(ContentRightsNotEligibleError):
            index_transcript(
                session, FakeEmbedder(), video_meta=META,
                rights=RightsSpec(status="revoked"),
                transcript_source=VTT, embedding_config=CONFIG,
            )


def test_cli_refuses_remote_host_and_hides_password(monkeypatch, capsys):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "index_transcript.py"
    spec = importlib.util.spec_from_file_location("index_transcript_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    secret = "super-secret-password-123"
    monkeypatch.setenv(
        "DATABASE_URL",
        f"postgresql+psycopg://user:{secret}@remote.example:5432/voxsearch_dev",
    )
    with pytest.raises(SystemExit):
        module._local_engine()
    out = capsys.readouterr().out
    assert secret not in out
    assert "host=remote.example" in out

    monkeypatch.setenv(
        "DATABASE_URL",
        f"postgresql+psycopg://user:{secret}@127.0.0.1:5432/voxsearch_dev",
    )
    engine, _, _, _ = module._local_engine()
    engine.dispose()
    assert secret not in capsys.readouterr().out


def test_manifest_bad_entry_continues(monkeypatch, capsys, tmp_path, engine):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "index_transcript.py"
    spec = importlib.util.spec_from_file_location("index_transcript_cli2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    good_file = tmp_path / "good.vtt"
    good_file.write_text(VTT, encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"file": str(good_file), "video_id": "bad", "attest_rights": True},
                {
                    "file": str(good_file),
                    "video_id": "DEMOvid0002",
                    "title": "DEMO",
                    "channel_id": "DEMOchan001",
                    "channel_title": "Demo",
                    "duration_seconds": 60,
                },
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "_local_engine", lambda: (engine, "127.0.0.1", 5432, "test"))
    monkeypatch.setattr(module, "_provider", lambda: FakeEmbedder())
    module.cmd_index_manifest(type("Args", (), {"manifest": str(manifest)})())
    out = capsys.readouterr().out
    assert "SKIP index=0" in out
    assert "manifest_ok=1 manifest_skipped=1" in out


def test_wipe_demo_only_demo_ids(monkeypatch, capsys, engine):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "index_transcript.py"
    spec = importlib.util.spec_from_file_location("index_transcript_cli3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with Session(engine) as session:
        channel = Channel(id=None, youtube_channel_id="DEMOchan001", title="Demo")
        session.add(channel)
        session.flush()
        session.add(
            Video(
                id=None,
                channel_id=channel.id,
                youtube_video_id="DEMOvid0001",
                title="Demo",
                duration_seconds=60,
            )
        )
        session.add(
            Video(
                id=None,
                channel_id=channel.id,
                youtube_video_id="REALvid0001",
                title="Real",
                duration_seconds=60,
            )
        )
        session.commit()

    monkeypatch.setattr(
        module, "_local_engine", lambda: (engine, "127.0.0.1", 5432, "test")
    )
    module.cmd_wipe_demo(type("Args", (), {"yes": True})())
    out = capsys.readouterr().out
    assert "demo_videos=1" in out
    with Session(engine) as session:
        remaining = [
            row[0]
            for row in session.execute(select(Video.youtube_video_id)).all()
        ]
    assert remaining == ["REALvid0001"]
