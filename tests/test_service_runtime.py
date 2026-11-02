"""Process ownership and privacy at the service boundary, without Telegram or MLX."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from veterinary_helper import runtime, service_runtime


def test_lock_prevents_second_owner_and_releases_after_exception(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), service_runtime.instance_lock(tmp_path):
        with (
            pytest.raises(ValueError, match="уже запущен"),
            service_runtime.instance_lock(tmp_path),
        ):
            pytest.fail("Second owner entered")
        raise RuntimeError("worker failed")
    with service_runtime.instance_lock(tmp_path):
        assert (tmp_path / "runtime/bot.lock").stat().st_mode & 0o777 == 0o600


def test_lock_released_after_process_killed(tmp_path: Path) -> None:
    program = (
        "from pathlib import Path; import sys, time; "
        "from veterinary_helper.service_runtime import instance_lock; "
        "lock = instance_lock(Path(sys.argv[1])); lock.__enter__(); "
        "print('locked', flush=True); time.sleep(60)"
    )
    process = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", program, str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "locked"
        with (
            pytest.raises(ValueError, match="уже запущен"),
            service_runtime.instance_lock(tmp_path),
        ):
            pytest.fail("Concurrent process entered")
    finally:
        process.kill()
        process.communicate(timeout=10)
    with service_runtime.instance_lock(tmp_path):
        pass


def test_lock_rejects_symlink(tmp_path: Path) -> None:
    (tmp_path / "runtime").mkdir()
    target = tmp_path / "other"
    target.write_text("untouched")
    (tmp_path / "runtime/bot.lock").symlink_to(target)
    with pytest.raises(OSError), service_runtime.instance_lock(tmp_path):
        pytest.fail("Symlink accepted")
    assert target.read_text() == "untouched"


@pytest.mark.parametrize("result", [None, 0, 7, "secret-error", RuntimeError("private-content")])
def test_runner_sanitizes_failures_and_overrides_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result: object
) -> None:
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=file-secret\n")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "old-secret")

    def fake_main(argv: list[str]) -> None:
        assert argv == ["--project-root", str(tmp_path)]
        assert os.environ["TELEGRAM_BOT_TOKEN"] == "file-secret"
        if isinstance(result, Exception):
            raise result
        if result is not None:
            raise SystemExit(result)

    monkeypatch.setattr(runtime, "main", fake_main)
    old_umask = os.umask(0o077)
    try:
        expected = 7 if result == 7 else (0 if result in (None, 0) else 1)
        assert service_runtime.run(tmp_path) == expected
    finally:
        os.umask(old_umask)
    path = tmp_path / "runtime/service.log"
    content = path.read_text()
    assert all(value not in content for value in ("secret", "private-content", "Traceback"))
    records = [json.loads(line) for line in content.splitlines()]
    assert records[0]["event"] == "starting"
    assert records[1]["exit_code"] == expected
    assert records[2]["seconds"] >= 0
    assert path.stat().st_mode & 0o777 == 0o600


def test_lifecycle_logs_are_bounded_and_private(tmp_path: Path) -> None:
    old_umask = os.umask(0o077)
    logger = service_runtime.service_logger(tmp_path)
    try:
        for _ in range(9000):
            service_runtime._record(logger, "starting")
    finally:
        for handler in logger.handlers:
            handler.close()
        os.umask(old_umask)
    paths = list((tmp_path / "runtime").glob("service.log*"))
    assert len(paths) == 3
    assert all(path.stat().st_size <= 256 * 1024 for path in paths)
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in paths)


def test_foreground_start_also_obeys_instance_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("VET_BACKEND", "demo")
    with service_runtime.instance_lock(tmp_path), pytest.raises(SystemExit, match="уже запущен"):
        runtime.main(["--project-root", str(tmp_path)])


def test_runner_cli_passes_selected_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setattr(service_runtime, "run", lambda root: calls.append(root) or 3)
    with pytest.raises(SystemExit) as exc:
        service_runtime.main(["--project-root", str(tmp_path)])
    assert exc.value.code == 3
    assert calls == [tmp_path]
