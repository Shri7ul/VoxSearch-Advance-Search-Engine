"""CLI for the M3 transcript indexing pipeline.

Reads DATABASE_URL from the process environment ONLY. Never reads .env, never
prints passwords or transcript text, and refuses non-local database hosts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, delete, func, inspect, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.models import (
    Channel,
    ContentRight,
    SourceAudioAsset,
    TranscriptAlignmentRun,
    TranscriptAsset,
    TranscriptSegment,
    TranscriptWord,
    Video,
    VideoChunk,
    YouTubeOAuthCredential,
)
from app.embeddings.contracts import EmbeddingConfig
from app.services.transcript_indexing_pipeline import (
    RightsSpec,
    VideoMeta,
    index_transcript,
)
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

ALLOWED_RIGHTS = {"creator_permission", "explicit_license"}


def _has_table(session: Session, model: object) -> bool:
    """Table guard: production has every table; minimal test DBs may not."""
    return bool(
        inspect(session.get_bind()).has_table(
            model.__tablename__, schema="voxsearch"
        )
    )


def _local_engine() -> tuple[object, str, int | None, str]:
    raw = os.environ.get("DATABASE_URL", "").strip()
    if not raw:
        raise SystemExit("DATABASE_URL must be provided in the environment")
    url = make_url(raw)
    host = url.host or ""
    database = url.database or ""
    print(f"TARGET host={host} port={url.port} db={database}")
    if host not in ("127.0.0.1", "localhost"):
        raise SystemExit("REFUSED: database host is not local")
    print("HOST CHECK: localhost OK")
    return create_engine(raw), host, url.port, database


def _provider() -> PersistentSubprocessEmbeddingProvider:
    python = os.environ.get("VOXSEARCH_EMBEDDING_PYTHON", "").strip()
    if not python:
        raise SystemExit("VOXSEARCH_EMBEDDING_PYTHON must be set")
    threads = os.environ.get("EMBEDDING_THREADS", "8").strip()
    return PersistentSubprocessEmbeddingProvider(
        worker_python=python,
        threads=int(threads) if threads.isdigit() else 8,
        request_timeout_seconds=300.0,
        startup_timeout_seconds=300.0,
    )


def _config() -> EmbeddingConfig:
    return EmbeddingConfig(
        model_path=os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH") or None,
        batch_size=8,
        max_length=256,
    )


def _meta(entry: dict) -> VideoMeta:
    return VideoMeta(
        youtube_video_id=entry["video_id"],
        title=entry["title"],
        channel_id=entry["channel_id"],
        channel_title=entry["channel_title"],
        duration_seconds=int(entry["duration_seconds"]),
        language=entry.get("language", "en"),
    )


def _rights(entry: dict) -> RightsSpec:
    value = entry.get("rights", "creator_permission")
    if isinstance(value, dict):
        authorization_type = value.get("authorization_type", "creator_permission")
        reference = value.get(
            "authorization_reference", "synthetic-demo-original-text"
        )
    else:
        authorization_type, reference = value, "synthetic-demo-original-text"
    if authorization_type not in ALLOWED_RIGHTS:
        raise ValueError(f"unsupported rights value: {authorization_type}")
    return RightsSpec(
        authorization_type=authorization_type,
        authorization_reference=reference,
    )


def _validate_entry(entry: object) -> dict:
    if not isinstance(entry, dict):
        raise ValueError("entry must be an object")
    required = (
        "file",
        "video_id",
        "title",
        "channel_id",
        "channel_title",
        "duration_seconds",
    )
    for key in required:
        if key not in entry:
            raise ValueError(f"missing field: {key}")
    if not isinstance(entry["video_id"], str) or len(entry["video_id"]) != 11:
        raise ValueError("video_id must be 11 characters")
    path = Path(entry["file"])
    if not path.is_file():
        raise ValueError("transcript file not found")
    _rights(entry)
    return entry


def _run_one(session: Session, provider, entry: dict) -> None:
    def progress(done: int, total: int) -> None:
        print(f"progress embedded={done} total={total}")

    result = index_transcript(
        session,
        provider,
        video_meta=_meta(entry),
        rights=_rights(entry),
        transcript_source=Path(entry["file"]),
        embedding_config=_config(),
        progress=progress,
    )
    total_seconds = sum(
        (
            result.parse_seconds,
            result.chunk_seconds,
            result.embed_seconds,
            result.persist_seconds,
        )
    )
    rate = result.embedded_count / result.embed_seconds if result.embed_seconds else 0.0
    print(
        f"video={result.youtube_video_id} status={result.status} "
        f"segments={result.segment_count} chunks={result.chunk_count} "
        f"embedded={result.embedded_count} skipped={result.skipped_as_unchanged} "
        f"parse_s={result.parse_seconds:.3f} chunk_s={result.chunk_seconds:.3f} "
        f"embed_s={result.embed_seconds:.3f} persist_s={result.persist_seconds:.3f} "
        f"total_s={total_seconds:.3f} chunks_per_embed_s={rate:.3f} "
        f"model={result.embedding_model_id}"
    )


def cmd_index(args: argparse.Namespace) -> None:
    entry = {
        "file": args.file,
        "video_id": args.video_id,
        "title": args.title,
        "channel_id": args.channel_id,
        "channel_title": args.channel_title,
        "duration_seconds": args.duration_seconds,
        "language": args.language,
        "rights": args.rights,
    }
    _validate_entry(entry)
    engine, _, _, _ = _local_engine()
    provider = _provider()
    try:
        with Session(engine) as session:
            _run_one(session, provider, entry)
    finally:
        provider.close()
        engine.dispose()


def cmd_index_manifest(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        raise SystemExit("manifest must be a JSON list")
    engine, _, _, _ = _local_engine()
    provider = _provider()
    ok = 0
    skipped = 0
    try:
        with Session(engine) as session:
            for index, entry in enumerate(manifest):
                try:
                    checked = _validate_entry(entry)
                except Exception as exc:
                    print(f"SKIP index={index} reason={type(exc).__name__}: {exc}")
                    skipped += 1
                    continue
                try:
                    _run_one(session, provider, checked)
                except Exception as exc:
                    print(f"FAILED index={index} reason={type(exc).__name__}: {exc}")
                    skipped += 1
                    continue
                ok += 1
    finally:
        provider.close()
        engine.dispose()
    print(f"manifest_ok={ok} manifest_skipped={skipped}")


def cmd_wipe_demo(args: argparse.Namespace) -> None:
    engine, _, _, _ = _local_engine()
    try:
        with Session(engine) as session:
            video_ids = [
                row[0]
                for row in session.execute(
                    select(Video.id).where(Video.youtube_video_id.like("DEMO%"))
                ).all()
            ]
            if not video_ids:
                print("demo_videos=0 demo_rows=0 deleted=0")
                return
            channel_ids = [
                row[0]
                for row in session.execute(
                    select(Video.channel_id).where(Video.id.in_(video_ids))
                ).all()
            ]
            counts = {}
            for name, model, column in (
                ("video_chunks", VideoChunk, VideoChunk.video_id),
                ("transcript_words", TranscriptWord, TranscriptWord.video_id),
                (
                    "transcript_alignment_runs",
                    TranscriptAlignmentRun,
                    TranscriptAlignmentRun.video_id,
                ),
                ("source_audio_assets", SourceAudioAsset, SourceAudioAsset.video_id),
                ("transcript_segments", TranscriptSegment, TranscriptSegment.video_id),
                ("transcript_assets", TranscriptAsset, TranscriptAsset.video_id),
                ("content_rights", ContentRight, ContentRight.video_id),
            ):
                if not _has_table(session, model):
                    continue
                counts[name] = int(
                    session.scalar(
                        select(func.count())
                        .select_from(model)
                        .where(column.in_(video_ids))
                    )
                    or 0
                )
            if _has_table(session, YouTubeOAuthCredential):
                counts["youtube_oauth_credentials"] = int(
                    session.scalar(
                        select(func.count())
                        .select_from(YouTubeOAuthCredential)
                        .where(YouTubeOAuthCredential.channel_id.in_(channel_ids))
                    )
                    or 0
                )
            total = sum(counts.values())
            print(f"demo_videos={len(video_ids)} demo_rows={total}")
            if not args.yes:
                print("REFUSED: pass --yes to confirm deletion")
                return
            for name, model, column in (
                ("video_chunks", VideoChunk, VideoChunk.video_id),
                ("transcript_words", TranscriptWord, TranscriptWord.video_id),
                (
                    "transcript_alignment_runs",
                    TranscriptAlignmentRun,
                    TranscriptAlignmentRun.video_id,
                ),
                ("source_audio_assets", SourceAudioAsset, SourceAudioAsset.video_id),
                ("transcript_segments", TranscriptSegment, TranscriptSegment.video_id),
                ("transcript_assets", TranscriptAsset, TranscriptAsset.video_id),
                ("content_rights", ContentRight, ContentRight.video_id),
            ):
                if _has_table(session, model):
                    session.execute(delete(model).where(column.in_(video_ids)))
            if _has_table(session, YouTubeOAuthCredential):
                session.execute(
                    delete(YouTubeOAuthCredential).where(
                        YouTubeOAuthCredential.channel_id.in_(channel_ids)
                    )
                )
            session.execute(delete(Video).where(Video.id.in_(video_ids)))
            remaining_channels = session.scalars(
                select(Channel.id).where(
                    Channel.id.in_(channel_ids),
                    ~Channel.id.in_(
                        select(Video.channel_id).where(Video.channel_id.in_(channel_ids))
                    ),
                )
            ).all()
            session.execute(delete(Channel).where(Channel.id.in_(remaining_channels)))
            session.commit()
            print(f"deleted={total}")
    finally:
        engine.dispose()


def cmd_stats(args: argparse.Namespace) -> None:
    engine, _, _, _ = _local_engine()
    try:
        with Session(engine) as session:
            for model in (
                Channel,
                Video,
                ContentRight,
                TranscriptAsset,
                TranscriptSegment,
                VideoChunk,
            ):
                print(
                    f"table={model.__tablename__} "
                    f"rows={session.scalar(select(func.count()).select_from(model))}"
                )
            rows = session.execute(
                select(
                    Video.youtube_video_id,
                    func.count(VideoChunk.id),
                    func.min(VideoChunk.start_ms),
                    func.max(VideoChunk.end_ms),
                )
                .join(VideoChunk, VideoChunk.video_id == Video.id, isouter=True)
                .group_by(Video.id, Video.youtube_video_id)
                .order_by(Video.youtube_video_id)
            ).all()
            for external_id, count, start_ms, end_ms in rows:
                first = start_ms / 1000.0 if start_ms is not None else -1.0
                last = end_ms / 1000.0 if end_ms is not None else -1.0
                print(
                    f"video={external_id} chunks={count} "
                    f"first_start_s={first:.1f} last_end_s={last:.1f}"
                )
    finally:
        engine.dispose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index")
    index.add_argument("--file", required=True)
    index.add_argument("--video-id", required=True)
    index.add_argument("--title", required=True)
    index.add_argument("--channel-id", required=True)
    index.add_argument("--channel-title", required=True)
    index.add_argument("--duration-seconds", type=int, required=True)
    index.add_argument("--language", default="en")
    index.add_argument("--rights", default="creator_permission")
    index.set_defaults(func=cmd_index)

    manifest = sub.add_parser("index-manifest")
    manifest.add_argument("--manifest", required=True)
    manifest.set_defaults(func=cmd_index_manifest)

    wipe = sub.add_parser("wipe-demo")
    wipe.add_argument("--yes", action="store_true")
    wipe.set_defaults(func=cmd_wipe_demo)

    stats = sub.add_parser("stats")
    stats.set_defaults(func=cmd_stats)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
