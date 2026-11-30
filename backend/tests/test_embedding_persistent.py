"""Offline tests for the persistent embedding worker/provider (M2b).

No model and no network: a tiny fake worker script speaks the same NDJSON
protocol. Every provider created here is closed by a fixture.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.api.search import get_query_embedding_service
from app.core.config import Settings
from app.embeddings import EmbeddingConfig, EmbeddingInferenceError, InvalidEmbeddingOutputError
from app.embeddings.query import QueryEmbeddingService
from app.embeddings.runtime import build_query_embedder
from embedding_worker.persistent import PersistentSubprocessEmbeddingProvider

FAKE = Path(__file__).with_name("fake_persistent_worker.py")
CONFIG = EmbeddingConfig()


@pytest.fixture
def providers(monkeypatch):
    monkeypatch.setenv("VOXSEARCH_PERSISTENT_WORKER_SCRIPT", str(FAKE))
    created: list[PersistentSubprocessEmbeddingProvider] = []

    def make(**kwargs):
        extra = {
            key: value for key, value in os.environ.items() if key.startswith("FAKE_")
        }
        provider = PersistentSubprocessEmbeddingProvider(
            worker_python=sys.executable, extra_env=extra, **kwargs
        )
        created.append(provider)
        return provider

    yield make
    for provider in created:
        provider.close()


def _alive(pid: int) -> bool:
    if os.name == "nt":
        output = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {pid}"], text=True, errors="ignore"
        )
        return str(pid) in output
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_handshake_and_five_requests_same_pid(providers, monkeypatch, tmp_path):
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("FAKE_MODE", "ok")
    monkeypatch.setenv("FAKE_LOG_FILE", str(log))
    provider = providers()
    service = QueryEmbeddingService(provider=provider, config=CONFIG)
    vectors = [service.embed(f"text {i}") for i in range(5)]
    assert all(v.dimension == 1024 for v in vectors)
    pids = [json.loads(line)["pid"] for line in log.read_text().splitlines() if line]
    assert len(pids) == 5
    assert len(set(pids)) == 1  # real interpreter PID is stable (venv launcher differs)
    assert all(pid > 0 for pid in pids)
    stats = provider.stats()
    assert stats["restarts"] == 0
    assert stats["requests_served"] == 5
    assert stats["last_startup_seconds"] > 0


def test_request_id_mismatch_kills_worker(providers, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "mismatch")
    provider = providers()
    with pytest.raises(InvalidEmbeddingOutputError):
        provider.embed(["text"], config=CONFIG)
    assert provider.pid() is None
    assert provider.stats()["restarts"] >= 1


@pytest.mark.parametrize(
    "mode", ["malformed", "oversized", "nonfinite", "wrong_count"]
)
def test_bad_responses_raise_and_kill_worker(providers, monkeypatch, mode):
    monkeypatch.setenv("FAKE_MODE", mode)
    provider = providers()
    with pytest.raises(InvalidEmbeddingOutputError):
        provider.embed(["text"], config=CONFIG)
    assert provider.pid() is None
    assert provider.stats()["restarts"] >= 1


def test_crash_then_retry_same_request_succeeds(providers, monkeypatch, tmp_path):
    crash = tmp_path / "crash.flag"
    crash.write_text("1", encoding="utf-8")
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("FAKE_MODE", "crash_flag")
    monkeypatch.setenv("FAKE_CRASH_FILE", str(crash))
    monkeypatch.setenv("FAKE_LOG_FILE", str(log))
    provider = providers()

    def remove_flag_after_first_request():
        while not log.exists() or not log.read_text(encoding="utf-8").strip():
            time.sleep(0.01)
        crash.unlink(missing_ok=True)

    thread = threading.Thread(target=remove_flag_after_first_request, daemon=True)
    thread.start()
    vectors = provider.embed(["recover me"], config=CONFIG)
    thread.join(timeout=2.0)
    assert len(vectors) == 1
    assert provider.stats()["requests_served"] == 1
    assert provider.stats()["restarts"] == 1


def test_timeout_kills_whole_process_tree(providers, monkeypatch, tmp_path):
    child_pid_file = tmp_path / "child.pid"
    monkeypatch.setenv("FAKE_MODE", "child_hang")
    monkeypatch.setenv("FAKE_CHILD_PID_FILE", str(child_pid_file))
    provider = providers(request_timeout_seconds=1.0, startup_timeout_seconds=10.0)
    with pytest.raises(EmbeddingInferenceError):
        provider.embed(["hang"], config=CONFIG)
    for _ in range(100):
        if child_pid_file.exists():
            break
        time.sleep(0.02)
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    for _ in range(100):
        if not _alive(child_pid):
            break
        time.sleep(0.02)
    assert not _alive(child_pid)
    assert provider.pid() is None


def test_eight_concurrent_callers_are_serialized(providers, monkeypatch, tmp_path):
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("FAKE_MODE", "ok")
    monkeypatch.setenv("FAKE_LOG_FILE", str(log))
    provider = providers()

    def call(index: int):
        rows = provider.embed([f"text {index}"], config=CONFIG)
        return rows[0][0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        markers = list(pool.map(call, range(8)))
    assert sorted(round(marker, 3) for marker in markers) == [
        0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08
    ]
    entries = [json.loads(line) for line in log.read_text().splitlines() if line]
    assert len(entries) == 8
    assert len({entry["pid"] for entry in entries}) == 1
    assert provider.stats()["requests_served"] == 8


def test_circuit_breaker_opens_then_recovers(providers, monkeypatch, tmp_path):
    crash = tmp_path / "crash.flag"
    crash.write_text("1", encoding="utf-8")
    monkeypatch.setenv("FAKE_MODE", "crash_flag")
    monkeypatch.setenv("FAKE_CRASH_FILE", str(crash))
    provider = providers(
        max_restarts=2, circuit_window_seconds=60.0, cooldown_seconds=0.2
    )
    with pytest.raises(EmbeddingInferenceError):
        provider.embed(["one"], config=CONFIG)
    with pytest.raises(EmbeddingInferenceError, match="circuit breaker"):
        provider.embed(["two"], config=CONFIG)
    assert provider.stats()["restarts"] == 2
    crash.unlink()
    time.sleep(0.3)
    vectors = provider.embed(["three"], config=CONFIG)
    assert len(vectors) == 1


def test_close_leaves_no_child_processes(providers, monkeypatch, tmp_path):
    child_pid_file = tmp_path / "child.pid"
    monkeypatch.setenv("FAKE_MODE", "child_hang")
    monkeypatch.setenv("FAKE_CHILD_PID_FILE", str(child_pid_file))
    provider = providers(request_timeout_seconds=0.5, startup_timeout_seconds=10.0)
    with pytest.raises(EmbeddingInferenceError):
        provider.embed(["hang"], config=CONFIG)
    for _ in range(100):
        if child_pid_file.exists():
            break
        time.sleep(0.02)
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    provider.close()
    assert not _alive(child_pid)
    assert provider.pid() is None


def test_settings_validation_and_wiring(monkeypatch):
    with pytest.raises(ValidationError):
        Settings(embedding_worker_mode="invalid")
    with pytest.raises(ValidationError):
        Settings(embedding_threads=0)
    with pytest.raises(ValidationError):
        Settings(embedding_threads=10000)
    settings = Settings(
        embedding_worker_mode="oneshot",
        embedding_threads=4,
        embedding_python=sys.executable,
    )
    embedder = build_query_embedder(settings)
    assert isinstance(embedder, QueryEmbeddingService)
    assert type(embedder.provider).__name__ == "SubprocessEmbeddingProvider"
    persistent = Settings(
        embedding_worker_mode="persistent",
        embedding_threads=4,
        embedding_python=sys.executable,
    )
    built = build_query_embedder(persistent)
    assert type(built.provider).__name__ == "PersistentSubprocessEmbeddingProvider"
    built.provider.close()


def test_search_dependency_returns_app_singleton():
    class _State:
        query_embedder = "SINGLETON"

    class _App:
        state = _State()

    class _Request:
        app = _App()

    assert get_query_embedding_service(_Request()) == "SINGLETON"
