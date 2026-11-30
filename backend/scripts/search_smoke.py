"""Read-only search smoke test against the local dev database.

Uses the existing QueryEmbeddingService + VideoChunkSearchService with the
persistent BGE-M3 worker. No HTTP route, no writes, no tuning.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.models import TranscriptAsset, Video
from app.embeddings.contracts import EmbeddingConfig
from app.embeddings.query import QueryEmbeddingService
from app.services.video_chunks import VideoChunkSearchService
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

QUERIES = [
    "How does backpropagation work in neural networks?",
    "what is the attention mechanism in transformers",
    "how do convolutional filters detect edges",
    "how to feed a sourdough starter",
    "fix a puncture in a bike tube",
    "how should I split my monthly income",
    "নিউরাল নেটওয়ার্ক কীভাবে শেখে?",
    "history of the Roman Empire",
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raw = os.environ.get("DATABASE_URL", "").strip()
    if not raw:
        raise SystemExit("DATABASE_URL must be provided in the environment")
    url = make_url(raw)
    host = url.host or ""
    print(f"TARGET host={host} port={url.port} db={url.database or ''}")
    if host not in ("127.0.0.1", "localhost"):
        raise SystemExit("REFUSED: database host is not local")
    print("HOST CHECK: localhost OK")

    worker_python = os.environ.get("VOXSEARCH_EMBEDDING_PYTHON", "").strip()
    if not worker_python:
        raise SystemExit("VOXSEARCH_EMBEDDING_PYTHON must be set")
    threads = os.environ.get("EMBEDDING_THREADS", "8").strip()
    provider = PersistentSubprocessEmbeddingProvider(
        worker_python=worker_python,
        threads=int(threads) if threads.isdigit() else 8,
        request_timeout_seconds=300.0,
        startup_timeout_seconds=300.0,
    )
    config = EmbeddingConfig(
        model_path=os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH") or None,
        batch_size=8,
        max_length=256,
    )
    engine = create_engine(raw)
    try:
        with Session(engine) as session:
            external = {
                row[0]: row[1]
                for row in session.execute(select(Video.id, Video.youtube_video_id)).all()
            }
            search = VideoChunkSearchService(session)
            embedder = QueryEmbeddingService(provider=provider, config=config)
            for index, query in enumerate(QUERIES):
                started = time.perf_counter()
                vector = embedder.embed(query)
                results = search.search(vector, top_k=5, model_id=config.model_id)
                latency = time.perf_counter() - started
                language = "bn" if index == 6 else "en"
                filtered = search.search(
                    vector, top_k=5, model_id=config.model_id, language=language
                )
                top_unfiltered = external.get(results[0].video_id, "?") if results else "none"
                top_filtered = external.get(filtered[0].video_id, "?") if filtered else "none"
                asset_video = dict(
                    session.execute(
                        select(TranscriptAsset.id, Video.youtube_video_id).join(
                            Video, TranscriptAsset.video_id == Video.id
                        )
                    ).all()
                )
                filtered_ids = [
                    asset_video.get(hit.transcript_asset_id, "?") for hit in filtered
                ]
                asset_languages = dict(
                    session.execute(select(TranscriptAsset.id, TranscriptAsset.language)).all()
                )
                wrong_language = sum(
                    1
                    for hit in filtered
                    if asset_languages.get(hit.transcript_asset_id) != language
                )
                print(
                    f"query_index={index} latency_s={latency:.3f} "
                    f"language_filter={language} top1_unfiltered={top_unfiltered} "
                    f"top1_filtered={top_filtered} "
                    f"filter_same={1 if top_unfiltered == top_filtered else 0} "
                    f"filtered_top5={filtered_ids} wrong_language={wrong_language}"
                )
                for rank, hit in enumerate(results, start=1):
                    print(
                        f"{rank} | {hit.score:.6f} | "
                        f"{external.get(hit.video_id, '?')} | "
                        f"{hit.start_seconds:.1f}-{hit.end_seconds:.1f} | "
                        f"{hit.text[:80]}"
                    )
    finally:
        provider.close()
        engine.dispose()


if __name__ == "__main__":
    main()
