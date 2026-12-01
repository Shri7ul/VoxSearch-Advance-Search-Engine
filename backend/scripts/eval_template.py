"""Generate an outline of indexed REAL videos for hand-labelling eval queries.

Prints at most 60 characters of chunk text. Reads DATABASE_URL from the
environment only and refuses non-local hosts. No writes to the database.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[2]
BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.db.models import Video, VideoChunk

SNIPPET_LIMIT = 60


def format_mmss(milliseconds: int) -> str:
    """Format milliseconds as ``mm:ss`` without exposing raw transcript text."""
    return f"{int(milliseconds // 60000)}:{int((milliseconds % 60000) // 1000):02d}"


def outline_snippet(text: str, limit: int = SNIPPET_LIMIT) -> str:
    """Whitespace-collapsed prefix of a chunk (at most ``limit`` characters)."""
    return " ".join(text.split())[:limit]


def build_skeleton(outline: list[dict]) -> list[dict]:
    """Pre-fill an eval query skeleton from an indexed-video outline."""
    return [
        {
            "id": f"real-{index:02d}",
            "kind": "owner-labeled",
            "query": "",
            "expected_video_ids": [item["video_id"]],
            "expected_window": {"start": item["start_s"], "end": item["end_s"]},
        }
        for index, item in enumerate(outline, start=1)
    ]


def _engine():
    raw = os.environ.get("DATABASE_URL", "").strip()
    if not raw:
        raise SystemExit("DATABASE_URL must be set in the environment")
    url = make_url(raw)
    host = url.host or ""
    print(f"TARGET host={host} port={url.port} db={url.database}")
    if host not in ("127.0.0.1", "localhost"):
        raise SystemExit("REFUSED: database host is not local")
    print("HOST CHECK: localhost OK")
    return create_engine(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--non-demo", action="store_true", help="only non-DEMO videos")
    parser.add_argument("--json", action="store_true", help="write eval/real_queries.json skeleton")
    args = parser.parse_args()

    engine = _engine()
    outline: list[dict] = []
    try:
        with Session(engine) as session:
            stmt = (
                select(
                    Video.youtube_video_id,
                    Video.title,
                    VideoChunk.chunk_index,
                    VideoChunk.start_ms,
                    VideoChunk.end_ms,
                    VideoChunk.text,
                )
                .join(VideoChunk, VideoChunk.video_id == Video.id)
                .order_by(Video.youtube_video_id, VideoChunk.chunk_index)
            )
            if args.non_demo:
                stmt = stmt.where(~Video.youtube_video_id.like("DEMO%"))
            for video_id, title, index, start_ms, end_ms, text in session.execute(stmt).all():
                snippet = outline_snippet(text)
                print(
                    f"video={video_id} title={title[:40]} chunk={index} "
                    f"{format_mmss(start_ms)}–{format_mmss(end_ms)} | {snippet}"
                )
                outline.append(
                    {
                        "video_id": video_id,
                        "title": title,
                        "chunk_index": int(index),
                        "start_s": round(start_ms / 1000, 3),
                        "end_s": round(end_ms / 1000, 3),
                    }
                )
    finally:
        engine.dispose()

    if args.json:
        target = ROOT / "eval" / "real_queries.json"
        if target.exists():
            existing = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                for entry in existing:
                    if entry.get("query"):
                        outline = [
                            item for item in outline
                            if item.get("chunk_index") != entry.get("chunk_index")
                            or item.get("video_id") != entry.get("expected_video_ids", [None])[0]
                        ]
        skeleton = build_skeleton(outline)
        target.write_text(json.dumps(skeleton, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {target.name} entries={len(skeleton)}")


if __name__ == "__main__":
    main()
