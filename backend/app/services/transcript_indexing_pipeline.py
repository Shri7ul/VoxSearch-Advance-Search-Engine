"""Reusable transcript -> normalize -> segment -> chunk -> embed -> persist pipeline.

Single facade for M3/M6. Reuses accepted services and adds only glue for one
transaction per video, unchanged-asset reuse, stale-chunk removal, bounded chunk
size, and numbers-only progress/timing. No HTTP, Celery, network or schema change.
"""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import and_, delete, func, select
from sqlalchemy.orm import Session

from app.db.models import (
    Channel,
    ContentRight,
    TranscriptAsset,
    TranscriptSegment,
    Video,
    VideoChunk,
)
from app.embeddings.contracts import EmbeddingConfig, EmbeddingProvider
from app.repositories.channel_repository import ChannelRepository
from app.repositories.content_rights_repository import (
    ACTIVE_STATUS,
    ContentRightsRepository,
)
from app.repositories.video_repository import VideoRepository
from app.services import ContentRightsNotEligibleError, transaction
from app.services.caption_indexing_service import caption_transcript_to_aligned_sentences
from app.services.content_rights_service import ContentRightsService
from app.services.transcript_ingestion_service import (
    IngestionResult,
    TranscriptIngestionService,
)
from app.services.video_chunks import VideoChunkPersistenceService
from app.transcripts.chunking import ChunkingConfig, build_production_chunks
from app.transcripts.contracts import TranscriptInput, TranscriptSource
from app.transcripts.normalization import normalize_text
from app.workers.indexing import IndexingAutomationService

MAX_CHUNK_WORDS = 110

DEFAULT_CHUNKING_CONFIG = ChunkingConfig(
    target_duration_seconds=30.0,
    min_duration_seconds=10.0,
    max_duration_seconds=45.0,
    overlap_seconds=3.0,
    target_min_words=60,
    target_max_words=100,
)


class IndexingPipelineError(RuntimeError):
    """Credential-free, closed error for indexing-pipeline failures."""


@dataclass(frozen=True)
class VideoMeta:
    youtube_video_id: str
    title: str
    channel_id: str
    channel_title: str
    duration_seconds: int
    language: str = "en"


@dataclass(frozen=True)
class RightsSpec:
    authorization_type: str = "creator_permission"
    authorization_reference: str = "synthetic-demo-original-text"
    status: str = ACTIVE_STATUS


@dataclass(frozen=True)
class IndexingResult:
    """Numbers-only outcome. Never contains transcript text."""

    video_id: uuid.UUID
    youtube_video_id: str
    asset_id: uuid.UUID
    segment_count: int
    chunk_count: int
    embedded_count: int
    skipped_as_unchanged: int
    parse_seconds: float
    chunk_seconds: float
    embed_seconds: float
    persist_seconds: float
    embedding_model_id: str
    status: str


class _DeferredCommitSession:
    """Delegate DB work but make nested service commits no-ops.

    Ingestion and chunk persistence each own a transaction() block. Passing
    this proxy lets the pipeline own the ONLY real commit, so a video is either
    fully indexed or not persisted at all.
    """

    def __init__(self, session: Session) -> None:
        object.__setattr__(self, "_session", session)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


@dataclass
class _State:
    chunks: Sequence[Any] = ()
    total: int = 0
    processed: int = 0
    chunk_seconds: float = 0.0
    embed_seconds: float = 0.0
    persist_seconds: float = 0.0


def _read_transcript(
    source: str | Path | TranscriptInput,
    *,
    video_id: uuid.UUID,
    rights_id: uuid.UUID,
    language: str,
) -> tuple[TranscriptInput, float]:
    from app.captions import load_caption_file, parse_vtt_result

    started = time.perf_counter()
    if isinstance(source, TranscriptInput):
        contract = source
    else:
        path = Path(source)
        if path.is_file():
            segments = load_caption_file(path).segments
        else:
            segments = parse_vtt_result(str(source)).segments
        contract = TranscriptInput(
            video_id=video_id,
            content_right_id=rights_id,
            source_type=TranscriptSource.CREATOR_PROVIDED,
            language=language,
            segments=list(segments),
        )
    return contract, time.perf_counter() - started


def _check_rights(spec: RightsSpec) -> None:
    candidate = ContentRight(
        id=uuid.uuid4(),
        video_id=uuid.uuid4(),
        authorization_type=spec.authorization_type,
        authorization_reference=spec.authorization_reference,
        status=spec.status,
        granted_at=datetime.now(timezone.utc),
    )
    if not ContentRightsService.is_active(candidate):
        raise ContentRightsNotEligibleError(
            "No valid, currently active rights record for this video."
        )


def _resolve_parents(
    session: Session, meta: VideoMeta, spec: RightsSpec
) -> tuple[Channel, Video, ContentRight]:
    channels = ChannelRepository(session)
    videos = VideoRepository(session)
    rights_repo = ContentRightsRepository(session)
    channel = channels.get_channel_by_youtube_id(meta.channel_id)
    if channel is None:
        channel = Channel(
            id=uuid.uuid4(),
            youtube_channel_id=meta.channel_id,
            title=meta.channel_title,
        )
    video = videos.get_video_by_youtube_id(meta.youtube_video_id)
    if video is None:
        video = Video(
            id=uuid.uuid4(),
            channel_id=channel.id,
            youtube_video_id=meta.youtube_video_id,
            title=meta.title,
            duration_seconds=meta.duration_seconds,
        )
    right = rights_repo.get_current_rights_by_video(video.id)
    if right is None:
        right = ContentRight(
            id=uuid.uuid4(),
            video_id=video.id,
            authorization_type=spec.authorization_type,
            authorization_reference=spec.authorization_reference,
            status=spec.status,
            granted_at=datetime.now(timezone.utc),
        )
    return channel, video, right


def _persist_parents(
    session: Session, channel: Channel, video: Video, right: ContentRight
) -> None:
    if session.get(Channel, channel.id) is None:
        session.add(channel)
        session.flush()
    if session.get(Video, video.id) is None:
        session.add(video)
        session.flush()
    if session.get(ContentRight, right.id) is None:
        session.add(right)
        session.flush()


def _prepared(contract: TranscriptInput) -> list[tuple[float, float, str]]:
    return [
        (segment.start_time, segment.end_time, normalize_text(segment.text).normalized)
        for segment in contract.segments
    ]


def _find_unchanged_asset(
    session: Session,
    video_id: uuid.UUID,
    rights_id: uuid.UUID,
    prepared: list[tuple[float, float, str]],
    config: EmbeddingConfig,
) -> uuid.UUID | None:
    assets = session.scalars(
        select(TranscriptAsset)
        .where(
            TranscriptAsset.video_id == video_id,
            TranscriptAsset.content_right_id == rights_id,
            TranscriptAsset.status == "completed",
        )
        .order_by(TranscriptAsset.created_at.desc())
    ).all()
    for asset in assets:
        rows = session.execute(
            select(
                TranscriptSegment.start_seconds,
                TranscriptSegment.end_seconds,
                TranscriptSegment.segment_text,
            )
            .where(TranscriptSegment.transcript_asset_id == asset.id)
            .order_by(TranscriptSegment.start_seconds.asc())
        ).all()
        existing = [(float(r[0]), float(r[1]), str(r[2])) for r in rows]
        if existing != prepared:
            continue
        has_chunk = session.scalar(
            select(VideoChunk.id)
            .where(
                VideoChunk.transcript_asset_id == asset.id,
                VideoChunk.model_id == config.model_id,
            )
            .limit(1)
        )
        if has_chunk is not None:
            return asset.id
    return None


def _chunk_indices(
    session: Session, asset_id: uuid.UUID, model_id: str
) -> tuple[int, ...]:
    rows = session.execute(
        select(VideoChunk.chunk_index).where(
            VideoChunk.transcript_asset_id == asset_id,
            VideoChunk.model_id == model_id,
        )
    ).all()
    return tuple(int(row[0]) for row in rows)


def index_transcript(
    session: Session,
    embedder: EmbeddingProvider,
    *,
    video_meta: VideoMeta,
    rights: RightsSpec,
    transcript_source: str | Path | TranscriptInput,
    embedding_config: EmbeddingConfig | None = None,
    chunking_config: ChunkingConfig | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> IndexingResult:
    """Index one video end to end in a single transaction."""
    _check_rights(rights)
    config = embedding_config or EmbeddingConfig(batch_size=8, max_length=256)
    if config.batch_size > 8 or config.max_texts > 64:
        raise IndexingPipelineError("embedding config exceeds worker batch limits")
    chunks_config = chunking_config or DEFAULT_CHUNKING_CONFIG

    channel, video, right = _resolve_parents(session, video_meta, rights)
    contract, parse_seconds = _read_transcript(
        transcript_source,
        video_id=video.id,
        rights_id=right.id,
        language=video_meta.language,
    )
    prepared = _prepared(contract)
    unchanged = _find_unchanged_asset(
        session, video.id, right.id, prepared, config
    )

    if unchanged is not None:
        current_indices = _chunk_indices(session, unchanged, config.model_id)
        chunk_count = len(current_indices)
        with transaction(session):
            _persist_parents(session, channel, video, right)
            _delete_stale_chunks(
                session,
                video_id=video.id,
                model_id=config.model_id,
                asset_id=unchanged,
                indices=current_indices,
            )
        return IndexingResult(
            video_id=video.id,
            youtube_video_id=video_meta.youtube_video_id,
            asset_id=unchanged,
            segment_count=len(prepared),
            chunk_count=chunk_count,
            embedded_count=0,
            skipped_as_unchanged=chunk_count,
            parse_seconds=round(parse_seconds, 3),
            chunk_seconds=0.0,
            embed_seconds=0.0,
            persist_seconds=0.0,
            embedding_model_id=config.model_id,
            status="unchanged",
        )

    aligned = caption_transcript_to_aligned_sentences(contract)
    state = _State()

    def timed_chunker(aligned_sentences, *, parent):
        started = time.perf_counter()
        chunks = build_production_chunks(
            aligned_sentences, parent=parent, config=chunks_config
        )
        state.chunk_seconds = time.perf_counter() - started
        for chunk in chunks:
            if chunk.word_count > MAX_CHUNK_WORDS:
                raise IndexingPipelineError(
                    f"chunk {chunk.index} has {chunk.word_count} words; cap {MAX_CHUNK_WORDS}"
                )
        state.chunks = chunks
        state.total = len(chunks)
        return chunks

    def timed_embed(texts, *, config):
        started = time.perf_counter()
        vectors = embedder.embed(texts, config=config)
        state.embed_seconds += time.perf_counter() - started
        state.processed += len(texts)
        if progress is not None:
            progress(state.processed, state.total)
        return vectors

    class _TimedProvider:
        def embed(self, texts, *, config):
            return timed_embed(texts, config=config)

    deferred = _DeferredCommitSession(session)
    automation = IndexingAutomationService(
        ingestion=TranscriptIngestionService(deferred),
        embedding_provider=_TimedProvider(),
        persistence=VideoChunkPersistenceService(deferred),
        chunker=timed_chunker,
        embedding_config=config,
        model_id=config.model_id,
    )

    started = time.perf_counter()
    with transaction(session):
        _persist_parents(session, channel, video, right)
        automation_result = automation.run(contract, aligned)
        _delete_stale_chunks(
            session,
            video_id=video.id,
            model_id=config.model_id,
            asset_id=uuid.UUID(automation_result.asset_id),
            indices=tuple(chunk.index for chunk in state.chunks),
        )
        state.persist_seconds = time.perf_counter() - started - state.embed_seconds

    return IndexingResult(
        video_id=video.id,
        youtube_video_id=video_meta.youtube_video_id,
        asset_id=uuid.UUID(automation_result.asset_id),
        segment_count=len(prepared),
        chunk_count=automation_result.chunk_count,
        embedded_count=automation_result.persisted_count,
        skipped_as_unchanged=0,
        parse_seconds=round(parse_seconds, 3),
        chunk_seconds=round(state.chunk_seconds, 3),
        embed_seconds=round(state.embed_seconds, 3),
        persist_seconds=round(max(0.0, state.persist_seconds), 3),
        embedding_model_id=config.model_id,
        status="indexed",
    )


def _delete_stale_chunks(
    session: Session,
    *,
    video_id: uuid.UUID,
    model_id: str,
    asset_id: uuid.UUID,
    indices: tuple[int, ...],
) -> int:
    current = and_(
        VideoChunk.transcript_asset_id == asset_id,
        VideoChunk.chunk_index.in_(indices) if indices else False,
    )
    result = session.execute(
        delete(VideoChunk).where(
            VideoChunk.video_id == video_id,
            VideoChunk.model_id == model_id,
            ~current,
        )
    )
    return int(result.rowcount or 0)


__all__ = [
    "DEFAULT_CHUNKING_CONFIG",
    "MAX_CHUNK_WORDS",
    "IndexingPipelineError",
    "IndexingResult",
    "RightsSpec",
    "VideoMeta",
    "index_transcript",
]
