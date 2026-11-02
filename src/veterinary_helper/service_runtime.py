"""Local process ownership and bounded, content-free service lifecycle records."""

import argparse
import importlib
import json
import logging
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import monotonic


@contextmanager
def instance_lock(project_root: Path) -> Iterator[None]:
    """Keep one foreground or managed polling process per project on Unix.

    The file must stay in place: deleting it would allow two different inodes
    to be locked concurrently. The OS releases the lock even after SIGKILL.
    """
    import fcntl

    directory = project_root / "runtime"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(directory / "bot.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Бот уже запущен для этого проекта. Сначала остановите его.") from None
        yield
    finally:
        os.close(descriptor)


def service_logger(project_root: Path) -> logging.Logger:
    """A dedicated logger; external libraries and arbitrary messages never feed it."""
    directory = project_root / "runtime"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "service.log"
    # Refuse symlinks and set restrictive permissions before the logging handler opens it.
    descriptor = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    os.fchmod(descriptor, 0o600)
    os.close(descriptor)
    handler = RotatingFileHandler(path, maxBytes=256 * 1024, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.Logger("veterinary_helper.service.lifecycle", logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    return logger


def _record(logger: logging.Logger, event: str, *, exit_code: int | None = None) -> None:
    record: dict[str, object] = {
        "time": datetime.now(UTC).isoformat(),
        "event": event,
        "pid": os.getpid(),
    }
    if exit_code is not None:
        record["exit_code"] = exit_code
    logger.info(json.dumps(record, ensure_ascii=False))


def run(project_root: Path) -> int:
    """Run with the project's .env; report only fixed lifecycle events and exit codes."""
    project_root = project_root.expanduser().resolve()
    # Rotated files also remain owner-only, regardless of the launching shell's umask.
    os.umask(0o077)
    logger = service_logger(project_root)
    started = monotonic()
    code = 0
    try:
        _record(logger, "starting")
        dotenv = importlib.import_module("dotenv")
        dotenv.load_dotenv(project_root / ".env", override=True)
        from veterinary_helper.runtime import main

        main(["--project-root", str(project_root)])
    except KeyboardInterrupt:
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except Exception:
        # Never log exception text: it may contain an API URL/token or document content.
        code = 1
    finally:
        _record(logger, "stopped" if code == 0 else "failed", exit_code=code)
        logger.info(json.dumps({"event": "uptime", "seconds": round(monotonic() - started, 3)}))
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
    return code


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Внутренний runner локального Telegram-сервиса")
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args(argv)
    raise SystemExit(run(args.project_root))


if __name__ == "__main__":
    main()
