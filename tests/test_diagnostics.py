"""Privacy and best-effort measurements at the local diagnostics boundary."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from veterinary_helper import diagnostics


def records(root: Path) -> list[dict[str, Any]]:
    path = root / "runtime/diagnostics.log"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_disabled_diagnostics_does_not_create_files(tmp_path: Path) -> None:
    diagnostics.record("finished", stage="generation", duration_ms=123.45)
    assert list(tmp_path.iterdir()) == []


def test_only_fixed_fields_and_allowlisted_values_are_written(tmp_path: Path) -> None:
    with diagnostics.diagnostics_session(tmp_path):
        diagnostics.record(
            "finished",
            stage="generation",
            code="ok",
            duration_ms=21.45678,
            queue_wait_ms=7.5,
            queue_depth=2,
        )
        diagnostics.record("error", stage="ocr", code="quality")
    first, second = records(tmp_path)
    assert set(first) == {
        "time",
        "event",
        "stage",
        "code",
        "duration_ms",
        "queue_wait_ms",
        "queue_depth",
    }
    assert first["duration_ms"] == 21.457
    assert first["queue_wait_ms"] == 7.5
    assert first["queue_depth"] == 2
    assert second["code"] == "quality"


def test_untrusted_strings_cannot_leak_to_record_or_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "PRIVATE-token-document-chat-12345678\nFORGED JSON"
    with diagnostics.diagnostics_session(tmp_path):
        diagnostics.record(secret, stage="generation")
        diagnostics.record("error", stage=secret)
        diagnostics.record("error", stage="generation", code=secret)
        diagnostics.record("finished", stage="pipeline", duration_ms=secret)  # type: ignore[arg-type]
    content = (tmp_path / "runtime/diagnostics.log").read_text()
    assert secret not in content
    assert "PRIVATE" not in content
    assert [record["code"] for record in records(tmp_path)] == ["unknown", "ok"]
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -1.0, True, [], {}, 10**9999],
    ids=["nan", "infinity", "negative", "boolean", "list", "dict", "huge_integer"],
)
def test_invalid_measurements_are_omitted(tmp_path: Path, value: Any) -> None:
    with diagnostics.diagnostics_session(tmp_path):
        diagnostics.record("finished", stage="ocr", duration_ms=value, queue_wait_ms=value)
    entry = records(tmp_path)[0]
    assert "duration_ms" not in entry and "queue_wait_ms" not in entry


def test_measurements_are_capped_and_depth_is_integer_only(tmp_path: Path) -> None:
    with diagnostics.diagnostics_session(tmp_path):
        diagnostics.record(
            "queued",
            stage="queue",
            duration_ms=1e100,
            queue_wait_ms=0,
            queue_depth=10**100,
        )
        for invalid in (True, -1, 2.5, "secret"):
            diagnostics.record("queued", stage="queue", queue_depth=invalid)  # type: ignore[arg-type]
    first, *remaining = records(tmp_path)
    assert first["duration_ms"] == diagnostics.MAX_DURATION_MS
    assert first["queue_wait_ms"] == 0
    assert first["queue_depth"] == diagnostics.MAX_QUEUE_DEPTH
    assert all("queue_depth" not in item for item in remaining)


@pytest.mark.parametrize("value", [[], {}, 1, None])
def test_invalid_event_stage_and_code_types_never_raise(tmp_path: Path, value: Any) -> None:
    with diagnostics.diagnostics_session(tmp_path):
        diagnostics.record(value, stage="ocr")
        diagnostics.record("error", stage=value)
        diagnostics.record("error", stage="ocr", code=value)
    assert len(records(tmp_path)) == 1
    assert records(tmp_path)[0]["code"] == "unknown"


def test_does_not_invoke_arbitrary_string_or_number_conversions(tmp_path: Path) -> None:
    class Private:
        def __str__(self) -> str:
            pytest.fail("Converted private object to text")

        def __float__(self) -> float:
            pytest.fail("Converted private object to number")

    private: Any = Private()
    with diagnostics.diagnostics_session(tmp_path):
        diagnostics.record("error", stage="ocr", code=private, duration_ms=private)
    assert records(tmp_path)[0]["code"] == "unknown"


def test_setup_failure_does_not_escape_or_disable_outer_session(tmp_path: Path) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    with (
        diagnostics.diagnostics_session(tmp_path / "working"),
        diagnostics.diagnostics_session(blocked),
    ):
        diagnostics.record("error", stage="startup", code="io_error")
    assert records(tmp_path / "working")[0]["code"] == "io_error"


def test_disk_handler_failure_does_not_expose_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("PRIVATE-token-clinical-document")

    with diagnostics.diagnostics_session(tmp_path):
        monkeypatch.setattr(diagnostics._handlers[-1], "emit", fail)
        diagnostics.record("error", stage="startup", code="io_error")
    assert capsys.readouterr() == ("", "")


def test_logging_default_error_output_is_suppressed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("PRIVATE-token-document")

    with diagnostics.diagnostics_session(tmp_path):
        monkeypatch.setattr(diagnostics._handlers[-1], "shouldRollover", fail)
        diagnostics.record("error", stage="ocr")
    assert capsys.readouterr() == ("", "")


def test_handler_close_failure_does_not_break_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with diagnostics.diagnostics_session(tmp_path):
        handler = diagnostics._handlers[-1]
        original = handler.close
        monkeypatch.setattr(handler, "close", lambda: (_ for _ in ()).throw(OSError("private")))
        diagnostics.record("finished", stage="startup")
    assert not diagnostics._handlers
    monkeypatch.setattr(handler, "close", original)
    original()


def test_nested_and_repeated_sessions_do_not_duplicate_or_leak_handlers(tmp_path: Path) -> None:
    outer, inner = tmp_path / "outer", tmp_path / "inner"
    with diagnostics.diagnostics_session(outer):
        diagnostics.record("started", stage="pipeline")
        with diagnostics.diagnostics_session(inner):
            diagnostics.record("finished", stage="generation")
        diagnostics.record("finished", stage="pipeline")
    with diagnostics.diagnostics_session(outer):
        diagnostics.record("finished", stage="startup")
    assert [r["stage"] for r in records(outer)] == ["pipeline", "pipeline", "startup"]
    assert [r["stage"] for r in records(inner)] == ["generation"]
    assert not diagnostics._handlers


def test_exception_in_body_is_preserved_and_sink_is_removed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="body"), diagnostics.diagnostics_session(tmp_path):
        raise ValueError("body")
    assert not diagnostics._handlers


def test_rotation_is_bounded_and_owner_only_even_with_permissive_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(diagnostics, "LOG_MAX_BYTES", 1024)
    previous = os.umask(0)
    try:
        with diagnostics.diagnostics_session(tmp_path):
            for _ in range(100):
                diagnostics.record("finished", stage="generation", duration_ms=1.2)
    finally:
        os.umask(previous)
    paths = list((tmp_path / "runtime").glob("diagnostics.log*"))
    assert len(paths) == 3
    assert all(path.stat().st_size <= 1024 for path in paths)
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in paths)
    assert diagnostics.LOG_BACKUPS == 2


def test_symlink_log_is_refused_without_modifying_target(tmp_path: Path) -> None:
    directory = tmp_path / "runtime"
    directory.mkdir()
    target = tmp_path / "untouched"
    target.write_text("private existing content")
    (directory / "diagnostics.log").symlink_to(target)
    with diagnostics.diagnostics_session(tmp_path):
        diagnostics.record("error", stage="startup")
    assert target.read_text() == "private existing content"
    assert not diagnostics._handlers


def test_worker_and_event_loop_threads_produce_valid_complete_records(tmp_path: Path) -> None:
    def write(index: int) -> None:
        diagnostics.record("finished", stage="pipeline", duration_ms=index)

    with diagnostics.diagnostics_session(tmp_path), ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(write, range(200)))
    assert len(records(tmp_path)) == 200
    assert {r["duration_ms"] for r in records(tmp_path)} == set(range(200))
