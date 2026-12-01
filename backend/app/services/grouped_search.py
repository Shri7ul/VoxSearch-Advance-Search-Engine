"""M5a video-level grouping of chunk hits into non-overlapping moments."""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Channel, TranscriptAsset, Video
from app.services.search_orchestration import UnifiedHit

OVERLAP_TOLERANCE_MS = 3000
"""Matches the chunker's 3 s overlap; larger overlaps are dropped."""
SNIPPET_MAX_CHARS = 300


@dataclass(frozen=True)
class VideoMoment:
    chunk_id: uuid.UUID
    start_ms: int
    end_ms: int
    jump_url: str
    snippet: str
    dense_score: float
    fusion_score: float | None = None


@dataclass(frozen=True)
class VideoGroup:
    youtube_video_id: str
    title: str
    channel_title: str
    duration_seconds: int
    language: str
    thumbnail_url: str
    best_score: float
    moments: tuple[VideoMoment, ...]


def _snippet(text: str) -> str:
    clean = " ".join(text.split())
    if len(clean) <= SNIPPET_MAX_CHARS:
        return clean
    cut = clean[:SNIPPET_MAX_CHARS]
    space = cut.rfind(" ")
    if space > SNIPPET_MAX_CHARS // 2:
        cut = cut[:space]
    return cut.rstrip() + "…"


def _jump_url(video_id: str, start_ms: int) -> str:
    return (
        "https://www.youtube.com/watch?v="
        f"{video_id}&t={math.floor(start_ms / 1000)}s"
    )


def _metadata(session: Session, video_ids: list[uuid.UUID]) -> dict[uuid.UUID, dict]:
    if not video_ids:
        return {}
    rows = session.execute(
        select(
            Video.id,
            Video.youtube_video_id,
            Video.title,
            Video.duration_seconds,
            Channel.title,
            TranscriptAsset.language,
        )
        .join(Channel, Video.channel_id == Channel.id)
        .join(
            TranscriptAsset,
            TranscriptAsset.video_id == Video.id,
        )
        .where(Video.id.in_(video_ids))
        .order_by(TranscriptAsset.created_at.asc())
    ).all()
    result: dict[uuid.UUID, dict] = {}
    for (
        video_pk,
        external_id,
        title,
        duration,
        channel_title,
        language,
    ) in rows:
        result.setdefault(
            video_pk,
            {
                "youtube_video_id": external_id,
                "title": title,
                "channel_title": channel_title,
                "duration_seconds": int(duration or 0),
                "language": language,
            },
        )
    return result


def group_hits(
    session: Session,
    hits: list[UnifiedHit],
    *,
    top_k: int,
    max_moments_per_video: int,
    min_dense_score: float | None = None,
) -> list[VideoGroup]:
    """Group hits by video, taking the best non-overlapping moments per video."""
    eligible = [
        hit
        for hit in hits
        if min_dense_score is None or hit.dense_score >= min_dense_score
    ]
    by_video: dict[uuid.UUID, list[UnifiedHit]] = {}
    for hit in eligible:
        by_video.setdefault(hit.video_id, []).append(hit)

    metadata = _metadata(session, list(by_video.keys()))
    groups: list[VideoGroup] = []
    for video_id, candidates in by_video.items():
        info = metadata.get(video_id)
        if info is None:
            continue
        candidates.sort(
            key=lambda hit: (
                -(hit.fusion_score if hit.fusion_score is not None else 0.0),
                -hit.dense_score,
                hit.chunk_index,
                str(hit.id),
            )
        )
        moments: list[VideoMoment] = []
        for hit in candidates:
            if len(moments) >= max_moments_per_video:
                break
            overlap = any(
                max(
                    0,
                    min(hit.end_ms, kept.end_ms) - max(hit.start_ms, kept.start_ms),
                )
                > OVERLAP_TOLERANCE_MS
                for kept in moments
            )
            if overlap:
                continue
            moments.append(
                VideoMoment(
                    chunk_id=hit.id,
                    start_ms=hit.start_ms,
                    end_ms=hit.end_ms,
                    jump_url=_jump_url(info["youtube_video_id"], hit.start_ms),
                    snippet=_snippet(hit.text),
                    dense_score=hit.dense_score,
                    fusion_score=hit.fusion_score,
                )
            )
        if not moments:
            continue
        groups.append(
            VideoGroup(
                youtube_video_id=info["youtube_video_id"],
                title=info["title"],
                channel_title=info["channel_title"],
                duration_seconds=info["duration_seconds"],
                language=info["language"] or "",
                thumbnail_url=(
                    "https://i.ytimg.com/vi/"
                    f"{info['youtube_video_id']}/hqdefault.jpg"
                ),
                best_score=max(moment.dense_score for moment in moments),
                moments=tuple(moments),
            )
        )
    groups.sort(key=lambda group: (-group.best_score, group.youtube_video_id))
    return groups[:top_k]


__all__ = [
    "OVERLAP_TOLERANCE_MS",
    "SNIPPET_MAX_CHARS",
    "VideoGroup",
    "VideoMoment",
    "group_hits",
]
