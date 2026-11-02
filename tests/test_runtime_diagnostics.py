"""Runtime enables diagnostics explicitly, preserving check-mode side-effect limits."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from veterinary_helper import runtime


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if name.startswith("VET_") or name in {"TELEGRAM_BOT_TOKEN", "HF_TOKEN"}:
            monkeypatch.delenv(name, raising=False)


def project(root: Path) -> Path:
    (root / "configs").mkdir()
    (root / "configs/system_prompt.txt").write_text("Ветеринарный помощник")
    return root


def test_check_does_not_create_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project(tmp_path)
    monkeypatch.setenv("VET_OCR_ENABLED", "false")
    with pytest.raises(SystemExit) as caught:
        runtime.main(["--project-root", str(tmp_path), "--check"])
    assert caught.value.code == 0
    assert not (tmp_path / "runtime").exists()


@pytest.mark.parametrize("missing_token", [False, True], ids=["invalid-settings", "missing-token"])
def test_startup_configuration_failure_is_recorded_before_service_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_token: bool
) -> None:
    project(tmp_path)
    monkeypatch.setenv("VET_OCR_ENABLED", "false")
    if not missing_token:
        monkeypatch.setenv("VET_BACKEND", "SECRET-invalid-backend")
    with pytest.raises(SystemExit):
        runtime.main(["--project-root", str(tmp_path)])
    content = (tmp_path / "runtime/diagnostics.log").read_text()
    assert "SECRET" not in content
    event = json.loads(content)
    assert event["stage"] == "startup" and event["code"] == "configuration"


@pytest.mark.parametrize(
    "failure,code",
    [
        (RuntimeError("SECRET-token-document"), "error"),
        (ImportError("SECRET-token-document"), "dependency"),
        (OSError("SECRET-token-document"), "io_error"),
    ],
)
def test_startup_failure_is_recorded_without_secret_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception, code: str
) -> None:
    project(tmp_path)
    monkeypatch.setenv("VET_OCR_ENABLED", "false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SECRET-token-document")

    async def fail(*args: Any, **kwargs: Any) -> None:
        raise failure

    monkeypatch.setattr("veterinary_helper.bot.run_bot", fail)
    monkeypatch.setattr(runtime, "create_service", lambda settings: object())
    with pytest.raises(SystemExit) as caught:
        runtime.main(["--project-root", str(tmp_path)])
    assert "SECRET" not in str(caught.value)
    content = (tmp_path / "runtime/diagnostics.log").read_text()
    assert "SECRET" not in content and "Traceback" not in content
    event = json.loads(content)
    assert event["stage"] == "startup" and event["code"] == code
