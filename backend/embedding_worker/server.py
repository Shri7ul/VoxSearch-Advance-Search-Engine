"""Long-lived BGE-M3 embedding server (M2b).

Loads the model ONCE at startup, then serves newline-delimited JSON requests on
stdin/stdout. It reuses the one-shot worker's validation/encode helpers so the
safety limits cannot drift.

Protocol
--------
Startup emits exactly one protocol line::

    {"ready":true,"dimension":1024,"model_id":"BAAI/bge-m3"}

Each request line carries ``request_id`` and is echoed by the response line::

    {"request_id":"...","op":"embed","vectors":[...],"provider_error":null}
    {"request_id":"...","op":"shutdown","ok":true}

Only ``protocol_out`` (a private copy of the original stdout) is used for these
lines; ``sys.stdout`` is redirected to stderr so any library print cannot
corrupt the stream.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

# Core stdout is reserved for protocol writes from the very first import.
_PROTOCOL_OUT = sys.stdout


def _physical_cores() -> int:
    try:
        import psutil  # available only in the embedding venv

        logical_false = psutil.cpu_count(logical=False)
        if logical_false:
            return int(logical_false)
    except Exception:
        pass
    return int(os.cpu_count() or 1)


def _thread_count() -> int:
    raw = os.environ.get("VOXSEARCH_EMBEDDING_THREADS", "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = min(4, _physical_cores())
    if not 1 <= value <= _physical_cores():
        value = min(4, _physical_cores())
    return value


def _startup_request() -> dict[str, Any]:
    """Model init uses the provider's config; per-request values stay bounded."""
    from embedding_worker import worker

    raw_batch = os.environ.get("VOXSEARCH_EMBEDDING_BATCH_SIZE", "4").strip()
    raw_length = os.environ.get("VOXSEARCH_EMBEDDING_MAX_LENGTH", "256").strip()
    try:
        batch_size = int(raw_batch)
    except ValueError:
        batch_size = 4
    try:
        max_length = int(raw_length)
    except ValueError:
        max_length = 256
    batch_size = max(1, min(batch_size, worker.MAX_BATCH_SIZE))
    max_length = max(1, min(max_length, worker.MAX_MAX_LENGTH))
    return {
        "texts": ["startup"],
        "model_id": (
            os.environ.get("VOXSEARCH_EMBEDDING_MODEL_ID", worker.DEFAULT_MODEL_ID)
            or worker.DEFAULT_MODEL_ID
        ),
        "model_path": os.environ.get("VOXSEARCH_EMBEDDING_MODEL_PATH") or None,
        "batch_size": batch_size,
        "max_length": max_length,
    }


def _write(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > _MAX_RESPONSE_BYTES:
        text = json.dumps(
            {
                "request_id": payload.get("request_id"),
                "vectors": [],
                "provider_error": "invalid_output",
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    _PROTOCOL_OUT.write(text + "\n")
    _PROTOCOL_OUT.flush()


_MAX_REQUEST_BYTES = 4_000_000
_MAX_RESPONSE_BYTES = 16_000_000


def _read_line() -> tuple[bytes | None, bool]:
    """Return (line, oversized). Drain oversized lines without blocking peers."""
    line = sys.stdin.buffer.readline(_MAX_REQUEST_BYTES + 1)
    if not line:
        return None, False
    oversized = len(line) > _MAX_REQUEST_BYTES and not line.endswith(b"\n")
    if oversized:
        while not line.endswith(b"\n"):
            chunk = sys.stdin.buffer.readline(_MAX_REQUEST_BYTES + 1)
            if not chunk:
                break
            line += chunk
    return line, oversized


def main() -> int:
    from embedding_worker import worker

    # Redirect python/library stdout before importing torch/FlagEmbedding.
    sys.stdout = sys.stderr

    threads = _thread_count()
    try:
        import torch

        torch.set_num_threads(threads)
    except Exception:
        pass

    startup_request = _startup_request()
    try:
        model = worker._load_model(startup_request)
    except Exception:
        # No handshake: the client sees EOF/short startup and reports a typed
        # model-load error. No traceback is written to the protocol channel.
        return 2

    _write(
        {
            "ready": True,
            "dimension": worker.DENSE_DIMENSION,
            "model_id": startup_request["model_id"],
        }
    )

    while True:
        line, oversized = _read_line()
        if line is None:
            break
        request_id: Any = None
        if not oversized:
            try:
                raw = json.loads(line.decode("utf-8"))
                if isinstance(raw, dict):
                    request_id = raw.get("request_id")
            except (ValueError, UnicodeDecodeError):
                raw = None

        if oversized or not isinstance(raw, dict):
            _write(
                {
                    "request_id": request_id,
                    "vectors": [],
                    "provider_error": "invalid_request",
                }
            )
            continue

        op = raw.get("op")
        if op == "shutdown":
            _write({"request_id": request_id, "op": "shutdown", "ok": True})
            break
        if op != "embed":
            _write(
                {
                    "request_id": request_id,
                    "vectors": [],
                    "provider_error": "invalid_request",
                }
            )
            continue

        normalized, reason = worker._validate_request(raw)
        if normalized is None or reason is not None:
            _write(
                {
                    "request_id": request_id,
                    "vectors": [],
                    "provider_error": reason or worker._REASON_INVALID_REQUEST,
                }
            )
            continue

        try:
            vectors = worker._encode_batches(model, normalized)
        except worker._WorkerTextTooLong:
            _write(
                {
                    "request_id": request_id,
                    "vectors": [],
                    "provider_error": worker._REASON_TEXT_TOO_LONG,
                }
            )
            continue
        except worker._WorkerInvalidOutput:
            _write(
                {
                    "request_id": request_id,
                    "vectors": [],
                    "provider_error": worker._REASON_INVALID_OUTPUT,
                }
            )
            continue
        except Exception:
            _write(
                {
                    "request_id": request_id,
                    "vectors": [],
                    "provider_error": worker._REASON_INFERENCE_ERROR,
                }
            )
            continue
        _write(
            {
                "request_id": request_id,
                "vectors": vectors,
                "provider_error": None,
            }
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
