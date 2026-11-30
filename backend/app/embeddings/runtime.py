"""Process-wide query embedder construction (M2b).

Builds ONE QueryEmbeddingService per API process. The provider is either the
original one-shot subprocess provider or the new persistent provider; both keep
the same EmbeddingProvider interface. No model is loaded here.
"""
from __future__ import annotations

import os

from app.core.config import Settings
from app.embeddings.contracts import EmbeddingConfig
from app.embeddings.query import QUERY_EMBEDDING_PYTHON_ENV, QueryEmbeddingService


def build_query_embedder(settings: Settings) -> QueryEmbeddingService:
    """Create the API-owned embedder (lazy worker; no model load)."""
    worker_python = (
        settings.embedding_python
        or os.environ.get(QUERY_EMBEDDING_PYTHON_ENV, "").strip()
    )
    config = EmbeddingConfig(
        model_id=settings.embedding_model_id,
        model_path=settings.embedding_model_path,
    )
    if not worker_python:
        # Preserve the original fail-closed behaviour: no interpreter means the
        # service raises QueryEmbeddingUnavailableError when used.
        return QueryEmbeddingService(config=config)

    if settings.embedding_worker_mode == "persistent":
        from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

        provider = PersistentSubprocessEmbeddingProvider(
            worker_python=worker_python,
            threads=settings.embedding_threads,
            request_timeout_seconds=settings.embedding_request_timeout_seconds,
            startup_timeout_seconds=settings.embedding_startup_timeout_seconds,
        )
    else:
        from embedding_worker.client import SubprocessEmbeddingProvider

        provider = SubprocessEmbeddingProvider(worker_python=worker_python)
    return QueryEmbeddingService(provider=provider, config=config)


__all__ = ["build_query_embedder"]
