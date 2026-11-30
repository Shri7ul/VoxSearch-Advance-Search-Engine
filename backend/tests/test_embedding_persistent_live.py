"""OPT-IN live test: persistent worker reuses one PID and matches one-shot.

Requires VOXSEARCH_LIVE_EMBEDDING=1 plus the interpreter/model-path env vars.
Both providers run against the same cached BGE-M3 snapshot, offline.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.embeddings import EmbeddingConfig, generate_embeddings
from app.embeddings.query import QueryEmbeddingService
from embedding_worker.client import SubprocessEmbeddingProvider
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

pytestmark = pytest.mark.live_embedding

_TEXTS = [
    "How does backpropagation work in neural networks?",
    "Backpropagation applies the chain rule to compute gradients.",
    "Sourdough bread needs a starter, flour, water and salt.",
]


def _settings() -> tuple[str, str]:
    if os.environ.get("VOXSEARCH_LIVE_EMBEDDING") != "1":
        pytest.skip("set VOXSEARCH_LIVE_EMBEDDING=1")
    python = os.environ.get("VOXSEARCH_EMBEDDING_PYTHON", "")
    model_path = os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH", "")
    assert python and Path(python).is_file()
    assert model_path and Path(model_path).is_dir()
    return python, model_path


def test_live_persistent_pid_and_vector_equivalence() -> None:
    python, model_path = _settings()
    config = EmbeddingConfig(model_path=model_path, batch_size=8, max_length=256)
    persistent = PersistentSubprocessEmbeddingProvider(
        worker_python=python,
        threads=int(os.environ.get("VOXSEARCH_LIVE_EMBEDDING_THREADS", "4")),
    )
    try:
        service = QueryEmbeddingService(provider=persistent, config=config)
        pids: list[int | None] = []
        vectors = []
        for text in _TEXTS:
            vectors.append(service.embed(text))
            pids.append(persistent.pid())
        print(f"persistent_launcher_pids={pids}")
        assert len(set(pids)) == 1
        assert pids[0] is not None
        stats = persistent.stats()
        print(f"persistent_stats={stats}")
        assert stats["restarts"] == 0
        assert stats["requests_served"] == 3

        oneshot = SubprocessEmbeddingProvider(
            worker_python=python, timeout_seconds=300.0
        )
        reference = generate_embeddings(_TEXTS, oneshot, config=config)
        for expected, actual in zip(reference.vectors, vectors):
            cosine = sum(x * y for x, y in zip(expected.values, actual.values))
            print(f"cosine_persistent_vs_oneshot={cosine:.9f}")
            assert cosine >= 0.9999
    finally:
        persistent.close()
