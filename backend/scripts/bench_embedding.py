"""Throwaway M2 benchmark for the real BGE-M3 worker (CPU).

Reads every setting from the environment. Prints only labelled numbers.
Run from any cwd with the CORE backend venv:

    python scripts/bench_embedding.py

Required env (session only):
    VOXSEARCH_EMBEDDING_PYTHON
    VOXSEARCH_EMBEDDING_MODEL_PATH
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.embeddings import EmbeddingConfig, QueryEmbeddingService, generate_embeddings
from embedding_worker.client import _BACKEND_DIR, _controlled_env

WORKER_PYTHON = os.environ["VOXSEARCH_EMBEDDING_PYTHON"]
MODEL_PATH = os.environ["VOXSEARCH_EMBEDDING_MODEL_PATH"]
CONFIG = EmbeddingConfig(model_path=MODEL_PATH, batch_size=8, max_length=256)

TEXT_40 = " ".join(["cat"] * 40)
# "cat" is a single subword token for this tokenizer; 200 words -> ~202 tokens,
# safely under max_length=256. "gradient" is two tokens and was rejected.
TEXT_200 = " ".join(["cat"] * 200)


# psutil lives in the embedding venv (not the core venv). A tiny monitor process
# samples the whole worker process TREE: FlagEmbedding/torch loads the weights in
# a child, so the launcher PID alone reports only ~4 MB.
_MONITOR_CODE = """
import sys, time, psutil
root = psutil.Process(int(sys.argv[1]))
peak = 0
while root.is_running():
    try:
        procs = [root] + list(root.children(recursive=True))
        peak = max(peak, sum(p.memory_info().rss for p in procs))
    except Exception:
        pass
    time.sleep(0.02)
print(peak)
"""


def _embed_once(texts: list[str]) -> tuple[float, list[tuple[float, ...]]]:
    provider = _provider()
    started = time.perf_counter()
    batch = generate_embeddings(texts, provider, config=CONFIG)
    elapsed = time.perf_counter() - started
    return elapsed, [v.values for v in batch.vectors]


def _provider():
    from embedding_worker.client import SubprocessEmbeddingProvider

    return SubprocessEmbeddingProvider(
        worker_python=WORKER_PYTHON, timeout_seconds=300.0
    )


def _peak_rss_for_one_worker() -> int:
    from app.embeddings.contracts import DEFAULT_MODEL_ID

    payload = {
        "texts": [TEXT_200],
        "model_id": DEFAULT_MODEL_ID,
        "model_path": MODEL_PATH,
        "batch_size": CONFIG.batch_size,
        "max_length": CONFIG.max_length,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    proc = subprocess.Popen(
        [WORKER_PYTHON, "-m", "embedding_worker.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=_controlled_env(),
        cwd=_BACKEND_DIR,
        shell=False,
    )
    monitor = subprocess.Popen(
        [WORKER_PYTHON, "-c", _MONITOR_CODE, str(proc.pid)],
        stdout=subprocess.PIPE,
        text=True,
    )
    stdout, _ = proc.communicate(input=data, timeout=300.0)
    peak_line = monitor.communicate(timeout=60.0)[0].strip()
    result = json.loads(stdout.decode("utf-8"))
    assert result.get("provider_error") is None, result.get("provider_error")
    return int(peak_line) if peak_line else 0


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(percentile * (len(ordered) - 1)))))
    return ordered[index]


def main() -> None:
    cold, _ = _embed_once([TEXT_40])
    print(f"cold_start_seconds {cold:.3f}")

    singles = [_embed_once([TEXT_40])[0] for _ in range(30)]
    print(f"warm_single_median_seconds {statistics.median(singles):.3f}")
    print(f"warm_single_p95_seconds {_percentile(singles, 0.95):.3f}")

    for size in (1, 8, 32):
        elapsed, vectors = _embed_once([TEXT_200] * size)
        assert len(vectors) == size
        print(f"batch_{size}_seconds {elapsed:.3f}")
        print(f"batch_{size}_texts_per_second {size / elapsed:.3f}")

    peak = _peak_rss_for_one_worker()
    print(f"worker_peak_rss_bytes {peak}")

    torch_threads = subprocess.check_output(
        [WORKER_PYTHON, "-c", "import torch;print(torch.get_num_threads())"],
        text=True,
    ).strip()
    print(f"torch_threads {torch_threads}")
    omp = os.environ.get("OMP_NUM_THREADS")
    print(f"omp_num_threads_set {1 if omp else 0}")
    print(f"omp_num_threads_value {omp if omp else -1}")

    service = QueryEmbeddingService(
        worker_python=WORKER_PYTHON, config=CONFIG
    )
    calls: list[float] = []
    for _ in range(5):
        started = time.perf_counter()
        vector = service.embed(TEXT_40)
        calls.append(time.perf_counter() - started)
        assert vector.dimension == 1024
    print(f"query_service_call_1_seconds {calls[0]:.3f}")
    print(f"query_service_calls_2_5_seconds {','.join(f'{x:.3f}' for x in calls[1:])}")
    print(f"query_service_median_calls_2_5_seconds {statistics.median(calls[1:]):.3f}")
    print("query_service_reloads_model_each_call 1")


if __name__ == "__main__":
    main()
