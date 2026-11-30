"""Throwaway M2b benchmark for real BGE-M3 (oneshot and persistent).

Reads every setting from the environment. Prints only labelled numbers.
Run with the CORE backend venv:

    python scripts/bench_embedding.py

Required env (session only):
    VOXSEARCH_EMBEDDING_PYTHON
    VOXSEARCH_EMBEDDING_MODEL_PATH
Optional:
    VOXSEARCH_BENCH_MODE=oneshot|persistent|both  (default oneshot)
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
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

WORKER_PYTHON = os.environ["VOXSEARCH_EMBEDDING_PYTHON"]
MODEL_PATH = os.environ["VOXSEARCH_EMBEDDING_MODEL_PATH"]
MODE = os.environ.get("VOXSEARCH_BENCH_MODE", "oneshot").strip().lower()

QUERY_12 = " ".join(["cat"] * 12)
TEXT_40 = " ".join(["cat"] * 40)
TEXT_200 = " ".join(["cat"] * 200)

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


def _config(batch_size: int = 8) -> EmbeddingConfig:
    return EmbeddingConfig(model_path=MODEL_PATH, batch_size=batch_size, max_length=256)


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(percentile * (len(ordered) - 1)))))
    return ordered[index]


def _oneshot_once(texts: list[str]) -> float:
    from embedding_worker.client import SubprocessEmbeddingProvider

    provider = SubprocessEmbeddingProvider(
        worker_python=WORKER_PYTHON, timeout_seconds=300.0
    )
    started = time.perf_counter()
    generate_embeddings(texts, provider, config=_config())
    return time.perf_counter() - started


def _oneshot_bench() -> None:
    print(f"oneshot_cold_start_seconds {_oneshot_once([TEXT_40]):.3f}")
    singles = [_oneshot_once([TEXT_40]) for _ in range(30)]
    print(f"oneshot_warm_single_median_seconds {statistics.median(singles):.3f}")
    print(f"oneshot_warm_single_p95_seconds {_percentile(singles, 0.95):.3f}")
    for size in (1, 8, 32):
        elapsed = _oneshot_once([TEXT_200] * size)
        print(f"oneshot_batch_{size}_seconds {elapsed:.3f}")
        print(f"oneshot_batch_{size}_texts_per_second {size / elapsed:.3f}")

    payload = {
        "texts": [TEXT_200],
        "model_id": "BAAI/bge-m3",
        "model_path": MODEL_PATH,
        "batch_size": 8,
        "max_length": 256,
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
    assert json.loads(stdout.decode("utf-8"))["provider_error"] is None
    print(f"oneshot_peak_rss_bytes {int(peak_line) if peak_line else 0}")

    service = QueryEmbeddingService(
        worker_python=WORKER_PYTHON, config=_config()
    )
    calls = []
    for _ in range(5):
        started = time.perf_counter()
        service.embed(TEXT_40)
        calls.append(time.perf_counter() - started)
    print(f"oneshot_query_service_call_1_seconds {calls[0]:.3f}")
    print(
        f"oneshot_query_service_calls_2_5_seconds "
        + ",".join(f"{value:.3f}" for value in calls[1:])
    )
    print("oneshot_query_service_reloads_model_each_call 1")


def _persistent_run(threads: int, batch_size: int = 8) -> dict[str, float]:
    provider = PersistentSubprocessEmbeddingProvider(
        worker_python=WORKER_PYTHON,
        threads=threads,
        request_timeout_seconds=300.0,
        startup_timeout_seconds=300.0,
    )
    config = _config(batch_size)
    service = QueryEmbeddingService(provider=provider, config=config)
    started = time.perf_counter()
    provider.start()
    cold = time.perf_counter() - started
    monitor = subprocess.Popen(
        [WORKER_PYTHON, "-c", _MONITOR_CODE, str(provider.pid())],
        stdout=subprocess.PIPE,
        text=True,
    )
    result: dict[str, float] = {"cold": cold}
    try:
        for label, text in (("query12", QUERY_12), ("text40", TEXT_40)):
            samples = []
            for _ in range(30):
                begin = time.perf_counter()
                service.embed(text)
                samples.append(time.perf_counter() - begin)
            result[f"{label}_median"] = statistics.median(samples)
            result[f"{label}_p95"] = _percentile(samples, 0.95)
        for size in (8, 32):
            begin = time.perf_counter()
            generate_embeddings([TEXT_200] * size, provider, config=config)
            elapsed = time.perf_counter() - begin
            result[f"batch_{size}_seconds"] = elapsed
            result[f"batch_{size}_chunks_per_second"] = size / elapsed
        stats = provider.stats()
        result["restarts"] = float(stats["restarts"])
        result["requests_served"] = float(stats["requests_served"])
    finally:
        provider.close()
    peak_line = monitor.communicate(timeout=60.0)[0].strip()
    result["peak_rss_bytes"] = float(int(peak_line) if peak_line else 0)
    return result


def _persistent_bench() -> None:
    results: dict[int, dict[str, float]] = {}
    for threads in (4, 8, 12):
        result = _persistent_run(threads)
        results[threads] = result
        print(f"persistent_threads_{threads}_cold_start_seconds {result['cold']:.3f}")
        for label in ("query12", "text40"):
            print(
                f"persistent_threads_{threads}_{label}_median_seconds "
                f"{result[f'{label}_median']:.3f}"
            )
            print(
                f"persistent_threads_{threads}_{label}_p95_seconds "
                f"{result[f'{label}_p95']:.3f}"
            )
        for size in (8, 32):
            print(
                f"persistent_threads_{threads}_batch_{size}_seconds "
                f"{result[f'batch_{size}_seconds']:.3f}"
            )
            print(
                f"persistent_threads_{threads}_batch_{size}_chunks_per_second "
                f"{result[f'batch_{size}_chunks_per_second']:.3f}"
            )
        print(f"persistent_threads_{threads}_peak_rss_bytes {int(result['peak_rss_bytes'])}")
        print(f"persistent_threads_{threads}_restarts {int(result['restarts'])}")

    def score(threads: int) -> float:
        data = results[threads]
        return (data["query12_median"] + data["text40_median"]) / 2.0

    best = min(score(t) for t in results)
    chosen = min(t for t in sorted(results) if score(t) <= best * 1.10)
    print(f"chosen_default_threads {chosen}")
    for threads in sorted(results):
        print(f"thread_score_{threads}_seconds {score(threads):.3f}")

    for batch_size in (4, 8):
        result = _persistent_run(chosen, batch_size=batch_size)
        size = 8
        print(
            f"chosen_threads_{chosen}_batch_size_{batch_size}_seconds "
            f"{result[f'batch_{size}_seconds']:.3f}"
        )
        print(
            f"chosen_threads_{chosen}_batch_size_{batch_size}_chunks_per_second "
            f"{result[f'batch_{size}_chunks_per_second']:.3f}"
        )


if __name__ == "__main__":
    if MODE in ("oneshot", "both"):
        _oneshot_bench()
    if MODE in ("persistent", "both"):
        _persistent_bench()
