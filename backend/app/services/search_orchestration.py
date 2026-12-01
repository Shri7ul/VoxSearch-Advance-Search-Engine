"""M5a retrieval orchestration: dense-only, hybrid RRF, and grouped output.

The public dense path keeps its exact ordering. Hybrid adds an OR-semantics
lexical leg, fuses with the accepted RRF/dedup services, and recomputes the TRUE
dense cosine for every surviving chunk (including lexical-only hits).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

from app.embeddings.query import QueryEmbeddingService
from app.repositories.lexical_search import LexicalSearchResult
from app.repositories.video_chunks import ChunkSearchResult, VideoChunkRepository
from app.services.deduplication import DeduplicationService
from app.services.hybrid_retrieval import HybridRetrievalResult
from app.services.lexical_search import KeywordSearchService
from app.services.rrf import DEFAULT_RRF_K, RRFFusionService
from app.services.video_chunks import VideoChunkSearchService

Mode = Literal["dense", "hybrid"]
DEFAULT_CANDIDATES_PER_LEG = 50


@dataclass(frozen=True)
class UnifiedHit:
    """Chunk-level hit with native and fused scores; never exposes raw vectors."""

    id: uuid.UUID
    video_id: uuid.UUID
    transcript_asset_id: uuid.UUID
    content_right_id: uuid.UUID
    chunk_index: int
    text: str
    start_ms: int
    end_ms: int
    duration_ms: int
    timestamp_precision: str
    word_count: int
    boundary_reason: str
    source_segment_refs: tuple[str, ...]
    overlap_sentence_indices: tuple[int, ...]
    diagnostics: tuple[str, ...]
    model_id: str
    youtube_video_id: str
    dense_score: float
    # ``None`` means no fusion ran (dense mode); only hybrid sets a value.
    fusion_score: float | None
    dense_rank: int | None
    lexical_rank: int | None

    @property
    def score(self) -> float:
        """Backward-compatible meaning: cosine similarity."""
        return self.dense_score

    @property
    def distance(self) -> float:
        return 1.0 - self.dense_score

    @property
    def start_seconds(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_seconds(self) -> float:
        return self.end_ms / 1000.0

    @classmethod
    def from_chunk(
        cls,
        chunk: ChunkSearchResult,
        *,
        dense_rank: int | None,
        lexical_rank: int | None,
        fusion_score: float | None,
    ) -> "UnifiedHit":
        return cls(
            id=chunk.id,
            video_id=chunk.video_id,
            transcript_asset_id=chunk.transcript_asset_id,
            content_right_id=chunk.content_right_id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            start_ms=chunk.start_ms,
            end_ms=chunk.end_ms,
            duration_ms=chunk.duration_ms,
            timestamp_precision=chunk.timestamp_precision,
            word_count=chunk.word_count,
            boundary_reason=chunk.boundary_reason,
            source_segment_refs=chunk.source_segment_refs,
            overlap_sentence_indices=chunk.overlap_sentence_indices,
            diagnostics=chunk.diagnostics,
            model_id=chunk.model_id,
            youtube_video_id=chunk.youtube_video_id,
            dense_score=chunk.score,
            fusion_score=fusion_score,
            dense_rank=dense_rank,
            lexical_rank=lexical_rank,
        )


class SearchOrchestrator:
    """Compose the accepted retrieval services behind one mode switch."""

    def __init__(self, session, embedder: QueryEmbeddingService) -> None:
        self._session = session
        self._embedder = embedder
        self._dense_service = VideoChunkSearchService(session)
        self._lexical_service = KeywordSearchService(session)
        self._chunk_repo = VideoChunkRepository(session)

    def search(
        self,
        query: str,
        *,
        top_k: int,
        mode: Mode = "dense",
        video_id: uuid.UUID | None = None,
        transcript_asset_id: uuid.UUID | None = None,
        model_id: str | None = None,
        language: str | None = None,
        max_duration_seconds: int | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        candidates_per_leg: int = DEFAULT_CANDIDATES_PER_LEG,
    ) -> list[UnifiedHit]:
        vector = self._embedder.embed(query)
        filters = dict(
            video_id=video_id,
            transcript_asset_id=transcript_asset_id,
            model_id=model_id,
            language=language,
            max_duration_seconds=max_duration_seconds,
        )
        candidates = min(100, max(top_k * 5, candidates_per_leg))
        dense = self._dense_service.search(
            vector, top_k=candidates if mode == "hybrid" else top_k, **filters
        )
        dense_ranks = {item.id: rank for rank, item in enumerate(dense, start=1)}

        if mode == "dense" or not dense:
            return [
                UnifiedHit.from_chunk(
                    item,
                    dense_rank=dense_ranks.get(item.id),
                    lexical_rank=None,
                    fusion_score=None,
                )
                for item in dense[:top_k]
            ]

        lexical: list[LexicalSearchResult] = self._lexical_service.search_any(
            query, top_k=candidates, **filters
        )
        lexical_ranks = {item.id: rank for rank, item in enumerate(lexical, start=1)}
        hybrid = HybridRetrievalResult(dense=tuple(dense), lexical=tuple(lexical))
        fused = RRFFusionService().fuse(hybrid, k=rrf_k)
        unique = DeduplicationService().deduplicate(fused)

        needed = [candidate.chunk_id for candidate in unique[: max(top_k * 2, top_k)]]
        full = {
            item.id: item
            for item in self._chunk_repo.fetch_scored(needed, vector.values)
        }
        hits: list[UnifiedHit] = []
        for candidate in unique:
            chunk = full.get(candidate.chunk_id)
            if chunk is None:
                continue
            hits.append(
                UnifiedHit.from_chunk(
                    chunk,
                    dense_rank=dense_ranks.get(chunk.id),
                    lexical_rank=lexical_ranks.get(chunk.id),
                    fusion_score=candidate.rrf_score,
                )
            )
        hits.sort(
            key=lambda hit: (
                -(hit.fusion_score if hit.fusion_score is not None else 0.0),
                -hit.dense_score,
                hit.chunk_index,
                str(hit.id),
            )
        )
        return hits[:top_k]


__all__ = ["DEFAULT_CANDIDATES_PER_LEG", "SearchOrchestrator", "UnifiedHit"]
