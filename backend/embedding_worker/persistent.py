"""Persistent subprocess embedding provider (M2b).

Same EmbeddingProvider interface as SubprocessEmbeddingProvider, but keeps ONE
worker process alive so the model is loaded once. Adds a lock, request-id
matching, process-tree cleanup, a restart circuit breaker and stats.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import queue
import subprocess
import threading
import time
import uuid
from typing import Any

from app.embeddings.contracts import (
    DENSE_DIMENSION,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    EmbeddingConfig,
    EmbeddingError,
    EmbeddingInferenceError,
    EmbeddingModelLoadError,
    InvalidEmbeddingInputError,
    InvalidEmbeddingOutputError,
)
from embedding_worker import client as _oneshot

DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_RESTARTS = 3
DEFAULT_CIRCUIT_WINDOW_SECONDS = 300.0
DEFAULT_COOLDOWN_SECONDS = 60.0
SHUTDOWN_WAIT_SECONDS = 2.0


class _Restartable(Exception):
    """Internal: a typed provider error that may be retried after a restart."""

    def __init__(self, public: EmbeddingError) -> None:
        super().__init__(str(public))
        self.public = public


def _thread_cap() -> int:
    try:
        import psutil  # only the embedding venv has it

        count = psutil.cpu_count(logical=False)
        if count:
            return int(count)
    except Exception:
        pass
    return int(os.cpu_count() or 1)


def _validate_threads(value: Any) -> int:
    try:
        threads = int(value)
    except (TypeError, ValueError):
        return min(4, _thread_cap())
    if not 1 <= threads <= _thread_cap():
        return min(4, _thread_cap())
    return threads


def _public_error(reason: str) -> EmbeddingError:
    if reason == "model_load_error":
        return EmbeddingModelLoadError("isolated model could not be loaded")
    if reason == "invalid_output":
        return InvalidEmbeddingOutputError("isolated model produced invalid dense output")
    if reason in ("invalid_request", "text_too_long"):
        return InvalidEmbeddingInputError(f"isolated worker rejected the request ({reason})")
    return EmbeddingInferenceError("isolated worker inference failed")


class PersistentSubprocessEmbeddingProvider:
    """One long-lived worker, lazy start, serialized requests, safe restarts."""

    def __init__(
        self,
        *,
        worker_python: str,
        threads: int = 4,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS,
        max_restarts: int = DEFAULT_MAX_RESTARTS,
        circuit_window_seconds: float = DEFAULT_CIRCUIT_WINDOW_SECONDS,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self._worker_python = worker_python
        self._threads = _validate_threads(threads)
        self._request_timeout = float(request_timeout_seconds)
        self._startup_timeout = float(startup_timeout_seconds)
        self._max_restarts = int(max_restarts)
        self._circuit_window = float(circuit_window_seconds)
        self._cooldown = float(cooldown_seconds)
        self._extra_env = dict(extra_env or {})

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._lines: queue.Queue[bytes | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._restart_times: list[float] = []
        self._last_restart = 0.0
        self._restarts = 0
        self._requests = 0
        self._last_startup_seconds = 0.0
        self._closed = False
        atexit.register(self.close)

    # --- public API ---------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            try:
                self._ensure_started(None)
            except _Restartable as exc:
                self._note_restart()
                raise exc.public from None

    def embed(self, texts: Any, *, config: EmbeddingConfig) -> list[list[float]]:
        if isinstance(texts, (str, bytes)):
            raise InvalidEmbeddingInputError("texts must be a sequence")
        texts_list = [str(text) for text in texts]
        payload = {
            "op": "embed",
            "request_id": uuid.uuid4().hex,
            "texts": texts_list,
            "model_id": config.model_id,
            "model_path": config.model_path,
            "batch_size": config.batch_size,
            "max_length": config.max_length,
        }
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise InvalidEmbeddingInputError(
                "embedding request is not JSON-serializable"
            ) from exc
        if len(data) > MAX_REQUEST_BYTES:
            raise InvalidEmbeddingInputError("embedding request is too large")

        with self._lock:
            fingerprint = (
                config.model_id,
                config.model_path,
                config.batch_size,
                config.max_length,
            )
            for attempt in (0, 1):
                try:
                    self._ensure_started(fingerprint)
                    raw = self._roundtrip(
                        data, payload["request_id"], expected=len(texts_list)
                    )
                    self._requests += 1
                    return raw
                except _Restartable as exc:
                    if attempt == 1:
                        self._note_restart()
                        raise exc.public from None
                    self._restart_after_failure()
            raise EmbeddingInferenceError("embedding worker unavailable")

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "restarts": self._restarts,
                "requests_served": self._requests,
                "last_startup_seconds": round(self._last_startup_seconds, 3),
            }

    def pid(self) -> int | None:
        with self._lock:
            return self._proc.pid if self._proc is not None else None

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is None:
                self._closed = True
                return
            if proc.poll() is None:
                try:
                    proc.stdin.write(
                        json.dumps({"op": "shutdown", "request_id": "close"}).encode()
                        + b"\n"
                    )
                    proc.stdin.flush()
                except (BrokenPipeError, OSError, AttributeError):
                    pass
                try:
                    proc.wait(timeout=SHUTDOWN_WAIT_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
            self._kill_tree()
            if self._reader is not None and self._reader.is_alive():
                self._reader.join(timeout=1.0)
            self._proc = None
            self._reader = None
            self._closed = True

    # --- process management -------------------------------------------------

    def _env(self, fingerprint: tuple[Any, ...] | None) -> dict[str, str]:
        env = _oneshot._controlled_env()
        env.update(
            {
                "OMP_NUM_THREADS": str(self._threads),
                "MKL_NUM_THREADS": str(self._threads),
                "NUMEXPR_NUM_THREADS": str(self._threads),
                "VOXSEARCH_EMBEDDING_THREADS": str(self._threads),
                "VOXSEARCH_EMBEDDING_MODEL_ID": (
                    str(fingerprint[0]) if fingerprint else "BAAI/bge-m3"
                ),
                "VOXSEARCH_EMBEDDING_BATCH_SIZE": (
                    str(fingerprint[2]) if fingerprint else "4"
                ),
                "VOXSEARCH_EMBEDDING_MAX_LENGTH": (
                    str(fingerprint[3]) if fingerprint else "256"
                ),
            }
        )
        if fingerprint and fingerprint[1]:
            env["VOXSEARCH_EMBEDDING_MODEL_PATH"] = str(fingerprint[1])
        env.update(self._extra_env)
        return env

    def _spawn(self, fingerprint: tuple[Any, ...] | None) -> None:
        # Optional test seam: a fake worker script speaking the same protocol.
        script = os.environ.get("VOXSEARCH_PERSISTENT_WORKER_SCRIPT")
        argv = (
            [self._worker_python, script]
            if script
            else [self._worker_python, "-m", "embedding_worker.server"]
        )
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=self._env(fingerprint),
            cwd=_oneshot._BACKEND_DIR,
            shell=False,
        )
        self._proc = proc
        self._lines = queue.Queue()
        self._reader = threading.Thread(
            target=self._read_loop, args=(proc,), daemon=True
        )
        self._reader.start()

    def _read_loop(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline(MAX_RESPONSE_BYTES + 1)
            if not line:
                self._lines.put(None)
                return
            self._lines.put(line)

    def _ensure_started(self, fingerprint: tuple[Any, ...] | None) -> None:
        if self._closed:
            raise _Restartable(EmbeddingInferenceError("embedding provider is closed"))
        if self._proc is None or self._proc.poll() is not None:
            self._check_breaker()
            started = time.perf_counter()
            self._spawn(fingerprint)
            try:
                line = self._lines.get(timeout=self._startup_timeout)
            except queue.Empty:
                self._kill_tree()
                raise _Restartable(
                    EmbeddingModelLoadError("embedding worker startup timed out")
                ) from None
            if line is None:
                self._kill_tree()
                raise _Restartable(
                    EmbeddingModelLoadError("embedding worker exited during startup")
                )
            try:
                handshake = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                handshake = None
            if (
                not isinstance(handshake, dict)
                or handshake.get("ready") is not True
                or handshake.get("dimension") != DENSE_DIMENSION
            ):
                self._kill_tree()
                raise _Restartable(
                    EmbeddingModelLoadError("embedding worker handshake failed")
                )
            self._last_startup_seconds = time.perf_counter() - started

    def _roundtrip(
        self, data: bytes, request_id: str, *, expected: int
    ) -> list[list[float]]:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise _Restartable(EmbeddingInferenceError("embedding worker not running"))
        try:
            proc.stdin.write(data + b"\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._kill_tree()
            raise _Restartable(
                EmbeddingInferenceError("embedding worker crashed")
            ) from None
        try:
            line = self._lines.get(timeout=self._request_timeout)
        except queue.Empty:
            self._kill_tree()
            raise _Restartable(
                EmbeddingInferenceError("embedding worker timed out")
            ) from None
        if line is None:
            self._kill_tree()
            raise _Restartable(EmbeddingInferenceError("embedding worker crashed"))
        if len(line) > MAX_RESPONSE_BYTES:
            self._kill_tree()
            raise _Restartable(
                InvalidEmbeddingOutputError("embedding response too large")
            )
        try:
            raw = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._kill_tree()
            raise _Restartable(
                InvalidEmbeddingOutputError("embedding response malformed")
            ) from None
        if not isinstance(raw, dict) or raw.get("request_id") != request_id:
            self._kill_tree()
            raise _Restartable(
                InvalidEmbeddingOutputError("embedding response id mismatch")
            )
        reason = raw.get("provider_error")
        if reason:
            public = _public_error(str(reason))
            if str(reason) in ("invalid_request", "text_too_long"):
                raise public
            self._kill_tree()
            raise _Restartable(public)
        vectors = raw.get("vectors")
        if (
            not isinstance(vectors, list)
            or len(vectors) != expected
            or any(
                isinstance(row, (str, bytes))
                or not isinstance(row, list)
                or len(row) != DENSE_DIMENSION
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in row
                )
                for row in vectors
            )
        ):
            self._kill_tree()
            raise _Restartable(
                InvalidEmbeddingOutputError("embedding response has invalid vectors")
            )
        return vectors

    # --- restart / cleanup --------------------------------------------------

    def _kill_tree(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10.0,
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
            else:
                proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        self._proc = None

    def _note_restart(self) -> None:
        self._restarts += 1
        self._last_restart = time.monotonic()
        self._restart_times.append(self._last_restart)

    def _check_breaker(self) -> None:
        now = time.monotonic()
        self._restart_times = [
            stamp for stamp in self._restart_times if now - stamp <= self._circuit_window
        ]
        if now - self._last_restart >= self._cooldown:
            self._restart_times.clear()
        if len(self._restart_times) >= self._max_restarts:
            raise EmbeddingInferenceError("embedding worker circuit breaker is open")

    def _restart_after_failure(self) -> None:
        self._kill_tree()
        self._note_restart()
        self._check_breaker()


__all__ = ["PersistentSubprocessEmbeddingProvider"]
