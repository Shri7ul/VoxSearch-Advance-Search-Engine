"""Fake persistent worker used by offline provider tests.

Speaks the same newline-delimited protocol as embedding_worker.server without
loading a model. Behaviour is selected with env vars:
  FAKE_MODE           ok | mismatch | malformed | oversized | nonfinite |
                      wrong_count | crash_after_1 | crash_flag | hang | child_hang
  FAKE_CRASH_FILE     when present, crash_flag mode exits without replying
  FAKE_CHILD_PID_FILE child_hang mode writes its child's PID here
  FAKE_LOG_FILE       append one JSON line per embed request (pid + request_id)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

DIM = 1024
MODE = os.environ.get("FAKE_MODE", "ok")
CRASH_FILE = os.environ.get("FAKE_CRASH_FILE", "")
CHILD_PID_FILE = os.environ.get("FAKE_CHILD_PID_FILE", "")
LOG_FILE = os.environ.get("FAKE_LOG_FILE", "")
MAX_RESPONSE = 16_000_000


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def log(payload: dict) -> None:
    if LOG_FILE:
        with open(LOG_FILE, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")


def vector(marker: float) -> list[float]:
    row = [0.0] * DIM
    row[0] = marker
    row[1] = (1.0 - marker * marker) ** 0.5
    return row


emit({"ready": True, "dimension": DIM, "model_id": "fake-model"})

count = 0
while True:
    line = sys.stdin.buffer.readline()
    if not line:
        break
    try:
        request = json.loads(line.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        emit({"request_id": None, "vectors": [], "provider_error": "invalid_request"})
        continue
    if not isinstance(request, dict):
        continue
    request_id = request.get("request_id")
    if request.get("op") == "shutdown":
        emit({"request_id": request_id, "op": "shutdown", "ok": True})
        break
    if request.get("op") != "embed":
        emit({"request_id": request_id, "vectors": [], "provider_error": "invalid_request"})
        continue
    count += 1
    log({"pid": os.getpid(), "request_id": request_id, "n": count})

    if MODE == "crash_flag" and CRASH_FILE and os.path.exists(CRASH_FILE):
        raise SystemExit(3)
    if MODE == "crash_after_1" and count == 1:
        raise SystemExit(3)
    if MODE == "hang" or MODE == "child_hang":
        if MODE == "child_hang":
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)"]
            )
            if CHILD_PID_FILE:
                with open(CHILD_PID_FILE, "w", encoding="utf-8") as handle:
                    handle.write(str(child.pid))
        time.sleep(120)
    if MODE == "malformed":
        sys.stdout.write("this is not json\n")
        sys.stdout.flush()
        continue
    if MODE == "oversized":
        sys.stdout.write("x" * (MAX_RESPONSE + 1) + "\n")
        sys.stdout.flush()
        continue

    texts = request.get("texts", [])
    marker = min(0.5, 0.01 * count)
    rows = [vector(marker) for _ in texts]
    response_id = "wrong-id" if MODE == "mismatch" else request_id
    if MODE == "nonfinite":
        rows = [[float("nan")] + [0.0] * (DIM - 1) for _ in texts]
    if MODE == "wrong_count" and rows:
        rows = rows[:-1]
    emit(
        {
            "request_id": response_id,
            "vectors": rows,
            "provider_error": None,
        }
    )
