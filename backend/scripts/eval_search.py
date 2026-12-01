"""Small, synthetic-data eval harness for VoxSearch retrieval.

HONESTY NOTE
------------
The seven indexed DEMO videos are original synthetic lectures and this query
set is hand-labelled. It is a REGRESSION GUARD and before/after comparison tool,
NOT evidence of real-world search quality. Do not generalize these numbers.

Reads all settings from the process environment only, refuses non-local hosts,
and calls the service layer (the same code path the API uses).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[2]
BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.embeddings.contracts import EmbeddingConfig
from app.embeddings.query import QueryEmbeddingService
from app.services.retrieval import VectorRetrievalService
from app.services.video_chunks import VideoChunkSearchService
from app.services.search_orchestration import SearchOrchestrator
from app.services.grouped_search import group_hits
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

QUERIES = ROOT / "eval" / "queries.json"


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


def _provider():
    python = os.environ.get("VOXSEARCH_EMBEDDING_PYTHON", "").strip()
    if not python:
        raise SystemExit("VOXSEARCH_EMBEDDING_PYTHON must be set")
    threads = os.environ.get("EMBEDDING_THREADS", "4").strip()
    return PersistentSubprocessEmbeddingProvider(
        worker_python=python,
        threads=int(threads) if threads.isdigit() else 4,
        request_timeout_seconds=300.0,
        startup_timeout_seconds=300.0,
    )


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]


def filter_queries(queries: list[dict], videos: str) -> list[dict]:
    """Restrict a labeled query set to DEMO, real, or all videos.

    Queries with no ``expected_video_ids`` are negatives and apply to every set.
    """
    if videos == "all":
        return list(queries)

    def wanted(entry: dict) -> bool:
        ids = entry.get("expected_video_ids", [])
        if not ids:
            return True
        return all(
            str(video_id).startswith("DEMO") == (videos == "demo")
            for video_id in ids
        )

    return [entry for entry in queries if wanted(entry)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="dense")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--queries", default=str(QUERIES))
    parser.add_argument("--videos", choices=["real", "demo", "all"], default="all")
    args = parser.parse_args()

    query_path = Path(args.queries)
    queries = json.loads(query_path.read_text(encoding="utf-8"))
    queries = filter_queries(queries, args.videos)
    engine = _engine()
    provider = _provider()
    config = EmbeddingConfig(
        model_path=os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH") or None,
        batch_size=8,
        max_length=256,
    )
    latencies: list[float] = []
    hits = {1: 0, 3: 0, 5: 0}
    mrr = 0.0
    window_total = 0
    window_hits = 0
    negatives: list[float] = []
    positive_top_scores: list[float] = []
    grouped_hits = {1: 0, 3: 0, 5: 0}
    grouped_mrr = 0.0
    failures: list[str] = []
    try:
        with Session(engine) as session:
            embedder = QueryEmbeddingService(provider=provider, config=config)
            search = VideoChunkSearchService(session)
            orchestrator = SearchOrchestrator(session, embedder)
            for entry in queries:
                started = time.perf_counter()
                results = orchestrator.search(
                    entry["query"], top_k=50, mode=args.mode,
                    model_id=config.model_id,
                )
                latencies.append(time.perf_counter() - started)
                videos = [hit.youtube_video_id for hit in results[: args.top_k]]
                if args.grouped:
                    groups = group_hits(
                        session, results, top_k=args.top_k,
                        max_moments_per_video=3,
                    )
                    group_videos = [group.youtube_video_id for group in groups]
                else:
                    group_videos = videos
                expected = set(entry["expected_video_ids"])
                if expected:
                    if results:
                        positive_top_scores.append(results[0].score)
                    for k in hits:
                        if expected.intersection(videos[:k]):
                            hits[k] += 1
                        if expected.intersection(group_videos[:k]):
                            grouped_hits[k] += 1
                    rank = next(
                        (i for i, video in enumerate(videos, start=1) if video in expected),
                        None,
                    )
                    if rank is not None:
                        mrr += 1.0 / rank
                    group_rank = next(
                        (i for i, video in enumerate(group_videos, start=1) if video in expected),
                        None,
                    )
                    if group_rank is not None:
                        grouped_mrr += 1.0 / group_rank
                    window = entry.get("expected_window")
                    if window:
                        window_total += 1
                        if any(
                            hit.youtube_video_id in expected
                            and hit.start_seconds <= window["end"]
                            and hit.end_seconds >= window["start"]
                            for hit in results[: args.top_k]
                        ):
                            window_hits += 1
                    if videos and videos[0] not in expected:
                        top3 = " ; ".join(
                            f"{i}|{hit.youtube_video_id}|"
                            f"{hit.start_seconds:.1f}-{hit.end_seconds:.1f}|{hit.score:.3f}"
                            for i, hit in enumerate(results[:3], start=1)
                        )
                        failures.append(f"{entry['id']} {entry['query'][:50]!r} -> {top3}")
                elif results:
                    negatives.append(results[0].score)
                    top3 = " ; ".join(
                        f"{i}|{hit.youtube_video_id}|{hit.score:.3f}"
                        for i, hit in enumerate(results[:3], start=1)
                    )
                    failures.append(f"{entry['id']} {entry['query'][:50]!r} -> {top3}")
        positives = [entry for entry in queries if entry["expected_video_ids"]]
        n = len(positives)
        print(f"query_set={query_path.name} videos={args.videos} mode={args.mode} queries={len(queries)} positives={n} negatives={len(queries)-n}")
        print(f"Hit@1={hits[1]/n:.3f} Hit@3={hits[3]/n:.3f} Hit@5={hits[5]/n:.3f} MRR={mrr/n:.3f}")
        if args.grouped:
            print(
                f"grouped_Hit@1={grouped_hits[1]/n:.3f} "
                f"grouped_Hit@3={grouped_hits[3]/n:.3f} "
                f"grouped_Hit@5={grouped_hits[5]/n:.3f} "
                f"grouped_MRR={grouped_mrr/n:.3f}"
            )
        print(
            f"window_hit_rate={(window_hits/window_total if window_total else 0):.3f} "
            f"window_labeled={window_total}"
        )
        print(
            f"latency_median_s={statistics.median(latencies):.3f} "
            f"latency_p95_s={_p95(latencies):.3f}"
        )
        print(
            "negative_top_scores="
            + (",".join(f"{score:.4f}" for score in negatives) if negatives else "none")
        )
        print(
            f"positive_top_score_min={min(positive_top_scores):.4f} "
            f"positive_top_score_median={statistics.median(positive_top_scores):.4f} "
            f"positive_top_score_max={max(positive_top_scores):.4f}"
        )
        print(f"failed_queries={len(failures)}")
        for line in failures:
            print("FAIL " + line)
    finally:
        provider.close()
        engine.dispose()


if __name__ == "__main__":
    main()
