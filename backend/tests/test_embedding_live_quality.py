"""OPT-IN quality checks for real BGE-M3 embeddings (M2).

Skipped unless ``VOXSEARCH_LIVE_EMBEDDING=1``. The same operator-supplied
interpreter/model-path guards as ``test_embedding_worker.py`` apply. No database,
no download, no writes. Run with ``-s`` to see the printed cosine scores.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from app.embeddings import (
    DENSE_DIMENSION,
    NORMALIZATION_TOLERANCE,
    EmbeddingConfig,
    generate_embeddings,
)
from embedding_worker.client import SubprocessEmbeddingProvider
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

pytestmark = pytest.mark.live_embedding


_PERSISTENT_PROVIDER: PersistentSubprocessEmbeddingProvider | None = None


def _persistent_provider(python: str) -> PersistentSubprocessEmbeddingProvider:
    global _PERSISTENT_PROVIDER
    if _PERSISTENT_PROVIDER is None:
        _PERSISTENT_PROVIDER = PersistentSubprocessEmbeddingProvider(
            worker_python=python,
            threads=int(os.environ.get("VOXSEARCH_LIVE_EMBEDDING_THREADS", "4")),
        )
    return _PERSISTENT_PROVIDER


def _live_settings() -> tuple[str, str]:
    if os.environ.get("VOXSEARCH_LIVE_EMBEDDING") != "1":
        pytest.skip(
            "opt-in live BGE-M3 quality test: set VOXSEARCH_LIVE_EMBEDDING=1, "
            "VOXSEARCH_EMBEDDING_PYTHON and VOXSEARCH_EMBEDDING_MODEL_PATH"
        )
    python = os.environ.get("VOXSEARCH_EMBEDDING_PYTHON", "")
    model_path = os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH", "")
    assert python and Path(python).is_file(), "embedding interpreter not found"
    assert model_path and Path(model_path).is_dir(), "model snapshot not found"
    return python, model_path


def _embed(texts: list[str], *, batch_size: int = 8) -> list[tuple[float, ...]]:
    python, model_path = _live_settings()
    config = EmbeddingConfig(
        model_path=model_path, batch_size=batch_size, max_length=256
    )
    if os.environ.get("VOXSEARCH_LIVE_EMBEDDING_PROVIDER") == "persistent":
        provider = _persistent_provider(python)
    else:
        provider = SubprocessEmbeddingProvider(
            worker_python=python, timeout_seconds=300.0
        )
    batch = generate_embeddings(texts, provider, config=config)
    return [v.values for v in batch.vectors]


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    norm_a = math.hypot(*a)
    norm_b = math.hypot(*b)
    assert norm_a > 0.0 and norm_b > 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


def test_live_embedding_dimension_finite_and_norm() -> None:
    vector = _embed(["A short sentence about gradient descent."])[0]
    norm = math.hypot(*vector)
    print(f"dimension={len(vector)} finite={all(math.isfinite(x) for x in vector)} norm={norm:.9f}")
    assert len(vector) == DENSE_DIMENSION
    assert all(math.isfinite(x) for x in vector)
    assert abs(norm - 1.0) <= NORMALIZATION_TOLERANCE


def test_live_embedding_determinism() -> None:
    target = "determinism probe: neural networks use gradient descent."
    texts = [target, target] + [f"filler sentence number {i}" for i in range(6)]
    vectors = _embed(texts)
    score = _cosine(vectors[0], vectors[1])
    print(f"determinism cosine={score:.9f}")
    assert score >= 0.9999


def test_live_embedding_batch_vs_single() -> None:
    target = "A chunk of transcript text about vector databases."
    single = _embed([target])[0]
    batch = _embed([target] + [f"filler passage {i}" for i in range(7)])[0]
    score = _cosine(single, batch)
    print(f"batch_vs_single cosine={score:.9f}")
    assert score >= 0.999


def test_live_embedding_semantic_sanity() -> None:
    query_ml = "How does backpropagation work in neural networks?"
    backprop = (
        "Backpropagation computes the gradient of the loss with respect to each "
        "weight by applying the chain rule from the output layer back to the "
        "input layer."
    )
    sourdough = (
        "To bake sourdough bread you need a healthy starter, flour, water and salt."
    )
    football = "The quarterback threw a long pass in the final minute of the game."
    query_tire = "how to fix a flat bicycle tire"
    tire = "Remove the wheel, pry off the tire, patch the inner tube, and pump it back up."
    photosynthesis = (
        "Photosynthesis converts sunlight, water and carbon dioxide into glucose "
        "and oxygen."
    )
    query_bn = "নিউরাল নেটওয়ার্কে ব্যাকপ্রোপাগেশন কীভাবে কাজ করে?"

    texts = [
        query_ml,
        backprop,
        sourdough,
        football,
        query_tire,
        tire,
        photosynthesis,
        query_bn,
    ]
    vectors = _embed(texts)
    v = dict(zip(texts, vectors))

    ml_scores = [
        (name, _cosine(v[query_ml], v[name]))
        for name in (backprop, sourdough, football)
    ]
    for name, score in ml_scores:
        print(f"ML query vs {name[:42]!r}: {score:.6f}")
    assert max(ml_scores, key=lambda pair: pair[1])[0] == backprop

    tire_scores = [
        (name, _cosine(v[query_tire], v[name]))
        for name in (tire, photosynthesis)
    ]
    for name, score in tire_scores:
        print(f"TIRE query vs {name[:42]!r}: {score:.6f}")
    assert max(tire_scores, key=lambda pair: pair[1])[0] == tire

    bn_scores = [
        (name, _cosine(v[query_bn], v[name]))
        for name in (backprop, sourdough)
    ]
    for name, score in bn_scores:
        print(f"BENGALI query vs {name[:42]!r}: {score:.6f}")
    assert max(bn_scores, key=lambda pair: pair[1])[0] == backprop
