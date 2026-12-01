"""CLI for the M3 transcript indexing pipeline.

Reads DATABASE_URL from the process environment ONLY. Never reads .env, never
prints passwords or transcript text, and refuses non-local database hosts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine, delete, func, inspect, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from uuid import uuid4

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
RIGHTS_MEANING = {
    "creator_permission": "creator explicitly granted permission to index this content",
    "explicit_license": "content is covered by an explicit license permitting indexing",
}
YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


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


def _validate_entry(entry: object, *, require_real: bool = False) -> dict:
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
    video_id = entry["video_id"]
    if not isinstance(video_id, str) or not YOUTUBE_ID_RE.fullmatch(video_id):
        raise ValueError("video_id must match ^[A-Za-z0-9_-]{11}$")
    if require_real and video_id.startswith("DEMO"):
        raise ValueError("DEMO ids are not allowed in a real manifest")
    path = Path(entry["file"])
    if path.suffix.lower() not in (".vtt", ".srt") or not path.is_file():
        raise ValueError("transcript file must be an existing .vtt or .srt file")
    if not isinstance(entry.get("title"), str) or not entry["title"].strip():
        raise ValueError("title is required")
    if not isinstance(entry.get("channel_title"), str) or not entry["channel_title"].strip():
        raise ValueError("channel_title is required")
    language = entry.get("language", "en")
    if not isinstance(language, str) or not 2 <= len(language) <= 16:
        raise ValueError("language must be a short code")
    duration = entry["duration_seconds"]
    if isinstance(duration, bool) or not isinstance(duration, int) or duration < 1:
        raise ValueError("duration_seconds must be an integer >= 1")
    _rights(entry)
    if not video_id.startswith("DEMO"):
        if not isinstance(entry.get("rights_note"), str) or not entry["rights_note"].strip():
            raise ValueError("rights_note is required for real videos")
        entry["rights_note"] = entry["rights_note"].strip()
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
    # Rights attestation is checked BEFORE opening a database connection: a real
    # manifest missing an attestation must never touch the database.
    real_entries = [
        entry
        for entry in manifest
        if isinstance(entry, dict)
        and isinstance(entry.get("video_id"), str)
        and not entry["video_id"].startswith("DEMO")
    ]
    missing = [
        entry["video_id"]
        for entry in real_entries
        if entry.get("attest_rights") is not True
    ]
    if missing:
        raise SystemExit(
            "REFUSED: rights attestation required (attest_rights=true) for real "
            f"videos: {', '.join(missing)}"
        )
    for entry in real_entries:
        print(
            f"RIGHTS ATTESTATION video={entry['video_id']}: operator attests "
            "having the right to index this content"
        )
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



def _max_tokens(texts: list[str]) -> list[int]:
    python = os.environ.get("VOXSEARCH_EMBEDDING_PYTHON", "").strip()
    model = os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH", "").strip()
    if python and model:
        code = (
            "import json,sys\n"
            "from transformers import AutoTokenizer\n"
            "t=AutoTokenizer.from_pretrained(sys.argv[1])\n"
            "texts=json.load(sys.stdin)\n"
            "print(json.dumps([len(t.encode(x,add_special_tokens=True,truncation=False)) for x in texts]))\n"
        )
        env = dict(os.environ)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        try:
            completed = subprocess.run(
                [python, "-c", code, model],
                input=json.dumps(texts).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                timeout=120,
                check=True,
            )
            return json.loads(completed.stdout.decode("utf-8"))
        except Exception:
            pass
    return [len(text.split()) * 2 for text in texts]  # conservative estimate


def _analyse(entry: dict) -> dict:
    from app.captions import load_caption_file
    from app.services.caption_indexing_service import caption_transcript_to_aligned_sentences
    from app.transcripts.chunking import chunk_sentences
    from app.services.transcript_indexing_pipeline import DEFAULT_CHUNKING_CONFIG
    from app.transcripts.contracts import TranscriptInput, TranscriptSource

    errors: list[str] = []
    warnings: list[str] = []
    try:
        checked = _validate_entry(entry, require_real=True)
    except Exception as exc:
        return {"errors": [f"{type(exc).__name__}: {exc}"], "warnings": []}
    try:
        parse = load_caption_file(checked["file"])
        contract = TranscriptInput(
            video_id=uuid4(), content_right_id=uuid4(),
            source_type=TranscriptSource.CREATOR_PROVIDED,
            language=checked.get("language", "en"),
            segments=list(parse.segments),
        )
        aligned = caption_transcript_to_aligned_sentences(contract)
        chunks = chunk_sentences(aligned, config=DEFAULT_CHUNKING_CONFIG)
        words = sum(len(segment.text.split()) for segment in parse.segments)
        max_tokens = max(_max_tokens([chunk.text for chunk in chunks]), default=0)
    except Exception as exc:
        return {
            "video_id": checked["video_id"],
            "errors": [f"{type(exc).__name__}: {exc}"],
            "warnings": [],
        }
    last_end = max((segment.end_time for segment in parse.segments), default=0.0)
    duration = checked["duration_seconds"]
    if last_end > duration * 1.02:
        warnings.append(f"last_cue_end={last_end:.1f}s exceeds declared duration by >2%")
    if last_end < duration * 0.85:
        warnings.append(f"last_cue_end={last_end:.1f}s is >15% short of declared duration")
    return {
        "video_id": checked["video_id"],
        "cues": parse.report.cues_kept,
        "words": words,
        "chunks": len(chunks),
        "max_tokens": max_tokens,
        "parse_report": parse.report.as_dict(),
        "errors": errors,
        "warnings": warnings,
    }


def _load_manifest(path: str) -> list:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        raise SystemExit("manifest must be a JSON list")
    return manifest


def cmd_validate_manifest(args: argparse.Namespace) -> None:
    manifest = _load_manifest(args.manifest)
    seen: set[str] = set()
    error_count = 0
    print("id | cues | words | est_chunks | max_tokens | parse_report | warnings/errors")
    for entry in manifest:
        analysis = _analyse(entry)
        video_id = analysis.get("video_id", "?")
        if video_id in seen:
            analysis.setdefault("errors", []).append("duplicate video id")
        seen.add(video_id)
        issues = analysis.get("errors", []) + analysis.get("warnings", [])
        report = analysis.get("parse_report", {})
        report_text = (
            f"kept={report.get('cues_kept', 0)} "
            f"sound={report.get('dropped_sound_only', 0)} "
            f"merged={report.get('merged_rolling_lines', 0)}"
        )
        print(
            f"{video_id} | {analysis.get('cues', 0)} | {analysis.get('words', 0)} | "
            f"{analysis.get('chunks', 0)} | {analysis.get('max_tokens', 0)} | "
            f"{report_text} | {'; '.join(issues) if issues else 'ok'}"
        )
        error_count += len(analysis.get("errors", []))
    print(f"validate_entries={len(manifest)} errors={error_count}")
    if error_count:
        raise SystemExit(1)


def cmd_dry_run(args: argparse.Namespace) -> None:
    cmd_validate_manifest(args)
    print("DRY RUN: parse and chunk only; no embeddings, no database writes")


def cmd_delete_video(args: argparse.Namespace) -> None:
    video_id = args.youtube_video_id
    if video_id.startswith("DEMO") and not args.allow_demo:
        raise SystemExit("REFUSED: DEMO ids need --allow-demo")
    engine, _, _, _ = _local_engine()
    try:
        with Session(engine) as session:
            video = session.scalar(
                select(Video).where(Video.youtube_video_id == video_id)
            )
            if video is None:
                print(f"video={video_id} not_found=1 deleted=0")
                return
            video_ids = [video.id]
            channel_ids = [video.channel_id]
            counts = {"videos": 1}
            for name, model, column in (
                ("video_chunks", VideoChunk, VideoChunk.video_id),
                ("transcript_words", TranscriptWord, TranscriptWord.video_id),
                ("transcript_alignment_runs", TranscriptAlignmentRun, TranscriptAlignmentRun.video_id),
                ("source_audio_assets", SourceAudioAsset, SourceAudioAsset.video_id),
                ("transcript_segments", TranscriptSegment, TranscriptSegment.video_id),
                ("transcript_assets", TranscriptAsset, TranscriptAsset.video_id),
                ("content_rights", ContentRight, ContentRight.video_id),
            ):
                if not _has_table(session, model):
                    continue
                counts[name] = int(
                    session.scalar(select(func.count()).select_from(model).where(column.in_(video_ids))) or 0
                )
            other_videos = int(
                session.scalar(
                    select(func.count())
                    .select_from(Video)
                    .where(
                        Video.channel_id.in_(channel_ids),
                        Video.id.notin_(video_ids),
                    )
                )
                or 0
            )
            counts["channel"] = 0 if other_videos else 1
            print(f"video={video_id} rows={counts}")
            if not args.yes:
                raise SystemExit("REFUSED: pass --yes to confirm deletion")
            for name, model, column in (
                ("video_chunks", VideoChunk, VideoChunk.video_id),
                ("transcript_words", TranscriptWord, TranscriptWord.video_id),
                ("transcript_alignment_runs", TranscriptAlignmentRun, TranscriptAlignmentRun.video_id),
                ("source_audio_assets", SourceAudioAsset, SourceAudioAsset.video_id),
                ("transcript_segments", TranscriptSegment, TranscriptSegment.video_id),
                ("transcript_assets", TranscriptAsset, TranscriptAsset.video_id),
                ("content_rights", ContentRight, ContentRight.video_id),
            ):
                if _has_table(session, model):
                    session.execute(delete(model).where(column.in_(video_ids)))
            session.execute(delete(Video).where(Video.id.in_(video_ids)))
            remaining = session.scalar(
                select(func.count()).select_from(Video).where(Video.channel_id.in_(channel_ids))
            )
            if remaining == 0:
                session.execute(delete(Channel).where(Channel.id.in_(channel_ids)))
            session.commit()
            print(f"deleted_video={video_id}")
    finally:
        engine.dispose()


def cmd_list_videos(args: argparse.Namespace) -> None:
    engine, _, _, _ = _local_engine()
    try:
        with Session(engine) as session:
            rows = session.execute(
                select(
                    Video.youtube_video_id, Video.title, TranscriptAsset.language,
                    Video.duration_seconds, Video.created_at,
                    func.count(VideoChunk.id),
                )
                .join(Channel, Video.channel_id == Channel.id)
                .outerjoin(TranscriptAsset, TranscriptAsset.video_id == Video.id)
                .outerjoin(VideoChunk, VideoChunk.video_id == Video.id)
                .group_by(Video.id, Video.youtube_video_id, Video.title,
                          TranscriptAsset.language, Video.duration_seconds, Video.created_at)
                .order_by(Video.youtube_video_id)
            ).all()
            print("id | title | language | duration | chunks | indexed_at")
            for external_id, title, language, duration, created, chunks in rows:
                print(
                    f"{external_id} | {title[:40]} | {language or ''} | "
                    f"{duration or 0} | {chunks} | "
                    f"{created.isoformat() if created else '-'}"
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

    validate = sub.add_parser("validate-manifest")
    validate.add_argument("--manifest", required=True)
    validate.set_defaults(func=cmd_validate_manifest)

    dry = sub.add_parser("dry-run")
    dry.add_argument("--manifest", required=True)
    dry.set_defaults(func=cmd_dry_run)

    delete = sub.add_parser("delete-video")
    delete.add_argument("--youtube-video-id", required=True)
    delete.add_argument("--allow-demo", action="store_true")
    delete.add_argument("--yes", action="store_true")
    delete.set_defaults(func=cmd_delete_video)

    listing = sub.add_parser("list-videos")
    listing.set_defaults(func=cmd_list_videos)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
