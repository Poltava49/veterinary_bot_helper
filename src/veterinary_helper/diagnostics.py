"""Best-effort, content-free local diagnostics; importing creates no files.

Only explicitly supported events/codes and bounded numeric measurements cross
this boundary. Never pass prompts, exception messages, paths or Telegram IDs.
"""

import json
import logging
import math
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from io import TextIOWrapper
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import cast

EVENTS = frozenset({"queued", "started", "finished", "timeout", "cancelled", "rejected", "error"})
STAGES = frozenset(
    {
        "queue",
        "pipeline",
        "generation",
        "ocr",
        "telegram_send",
        "telegram_download",
        "telegram_polling",
        "telegram_typing",
        "startup",
        "guardrail",
    }
)
CODES = frozenset(
    {
        "ok",
        "error",
        "unknown",
        "timeout",
        "cancelled",
        "busy",
        "rate_limited",
        "token_limit",
        "generation_timeout",
        "context_limit",
        "incomplete_response",
        "unavailable",
        "guardrail_error",
        "blocked_response",
        "languages",
        "size",
        "file",
        "format",
        "pixels",
        "frames",
        "result",
        "empty",
        "text_size",
        "quality",
        "network",
        "auth",
        "conflict",
        "rate_limit",
        "bad_request",
        "api_error",
        "dependency",
        "configuration",
        "io_error",
    }
)
MAX_DURATION_MS = 86_400_000
MAX_QUEUE_DEPTH = 1_000_000
LOG_MAX_BYTES = 256 * 1024
LOG_BACKUPS = 2

_lock = threading.RLock()
_handlers: list[RotatingFileHandler] = []


class _PrivateHandler(RotatingFileHandler):
    """No stderr traceback on disk failure; all opened generations are private."""

    def _open(self) -> TextIOWrapper:
        descriptor = os.open(
            self.baseFilename, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600
        )
        try:
            os.fchmod(descriptor, 0o600)
            return os.fdopen(descriptor, "a", encoding="utf-8")
        except BaseException:
            os.close(descriptor)
            raise

    def handleError(self, record: logging.LogRecord) -> None:
        # Logging's default prints its record/traceback to stderr in development.
        # Exception text may contain credentials, paths or clinical documents.
        pass


def _measurement(value: object, maximum: int) -> float | None:
    # Exact builtins avoid arbitrary __float__/__str__ methods and exclude bool.
    if type(value) not in (int, float):
        return None
    try:
        numeric = float(cast(int | float, value))
    except (ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(numeric) or numeric < 0:
        return None
    return round(min(numeric, maximum), 3)


def record(
    event: str,
    *,
    stage: str,
    code: str = "ok",
    duration_ms: float | None = None,
    queue_wait_ms: float | None = None,
    queue_depth: int | None = None,
) -> None:
    """Write one allowlisted event, or drop it; telemetry never raises to callers."""
    try:
        if type(event) is not str or event not in EVENTS:
            return
        if type(stage) is not str or stage not in STAGES:
            return
        safe_code = code if type(code) is str and code in CODES else "unknown"
        values: dict[str, object] = {
            "time": datetime.now(UTC).isoformat(),
            "event": event,
            "stage": stage,
            "code": safe_code,
        }
        for name, value in (("duration_ms", duration_ms), ("queue_wait_ms", queue_wait_ms)):
            number = _measurement(value, MAX_DURATION_MS)
            if number is not None:
                values[name] = number
        if type(queue_depth) is int and queue_depth >= 0:
            values["queue_depth"] = min(queue_depth, MAX_QUEUE_DEPTH)
        encoded = json.dumps(values, ensure_ascii=False, allow_nan=False)
        entry = logging.LogRecord("vet.diagnostics", logging.INFO, "", 0, encoded, (), None)
        with _lock:
            if _handlers:
                _handlers[-1].handle(entry)
    except Exception:
        # Even formatter, filesystem, rotation or handler failures are non-fatal.
        return


@contextmanager
def diagnostics_session(project_root: Path) -> Iterator[None]:
    """Enable a private bounded JSONL sink only for an explicit runtime session.

    Nested sessions temporarily replace the active sink, without duplicate
    events. Failed setup preserves an existing outer session, if present.
    A shared lock serializes worker/event-loop writes and handler shutdown.
    """
    handler: RotatingFileHandler | None = None
    try:
        with _lock:
            directory = project_root / "runtime"
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            handler = _PrivateHandler(
                directory / "diagnostics.log",
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUPS,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            _handlers.append(handler)
    except Exception:
        if handler is not None:
            with suppress(Exception):
                handler.close()
        handler = None
    try:
        yield
    finally:
        if handler is not None:
            with _lock:
                # Another nested session can finish first; remove by identity.
                _handlers[:] = [item for item in _handlers if item is not handler]
                with suppress(Exception):
                    handler.close()
