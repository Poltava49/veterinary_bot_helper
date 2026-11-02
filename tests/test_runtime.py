"""Explicit application configuration and startup without a real Telegram connection."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from veterinary_helper import runtime
from veterinary_helper.llm import DemoGenerator
from veterinary_helper.settings import Settings


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if name.startswith("VET_") or name in {"TELEGRAM_BOT_TOKEN", "HF_TOKEN"}:
            monkeypatch.delenv(name, raising=False)


def project(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/system_prompt.txt").write_text("Отвечай по-русски только про животных.")
    return tmp_path


def test_cli_dotenv_explicit_root_and_environment_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("VET_BACKEND=mlx\nTELEGRAM_BOT_TOKEN=placeholder\n")
    monkeypatch.setenv("VET_BACKEND", "demo")
    settings = runtime.load_settings(tmp_path)
    assert settings.backend == "demo"
    assert settings.telegram_bot_token == "placeholder"
    assert "placeholder" not in repr(settings)


@pytest.mark.parametrize(
    "name,value",
    [
        ("VET_BACKEND", "unknown"),
        ("VET_ALLOW_BASE_MODEL", "yes"),
        ("VET_OCR_ENABLED", "1"),
        ("VET_ALLOWED_USER_IDS", "secret"),
        ("VET_ALLOWED_USER_IDS", "-1"),
        ("VET_MAX_TOKENS", "x"),
        ("VET_MAX_TOKENS", "0"),
        ("VET_MAX_CONTEXT_TOKENS", "256"),
        ("VET_GENERATION_TIMEOUT_SECONDS", "nan"),
        ("VET_GENERATION_TIMEOUT_SECONDS", "0"),
        ("VET_GENERATION_TIMEOUT_SECONDS", "abc"),
    ],
)
def test_bad_runtime_settings_fail_without_leaking_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as exc:
        Settings.from_env(tmp_path)
    assert "secret" not in str(exc.value)


def test_valid_runtime_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "VET_BACKEND": "mlx",
        "VET_ALLOWED_USER_IDS": "123,456",
        "VET_ADAPTER_DIR": "artifacts/adapter",
        "VET_ALLOW_BASE_MODEL": "true",
        "VET_OCR_ENABLED": "false",
    }.items():
        monkeypatch.setenv(name, value)
    settings = Settings.from_env(tmp_path)
    assert settings.allowed_user_ids == frozenset({123, 456})
    assert settings.adapter_dir == tmp_path / "artifacts/adapter"
    assert settings.allow_base_model and not settings.ocr_enabled


def test_readiness_has_no_token_values_or_network(tmp_path: Path) -> None:
    settings = Settings(
        project(tmp_path), telegram_bot_token="hidden-placeholder", ocr_enabled=False
    )
    report = runtime.check_readiness(settings)
    assert report["model_ready"] and report["ocr_ready"]
    assert report["telegram_token_configured"]
    assert "hidden-placeholder" not in json.dumps(report)
    assert isinstance(runtime.create_generator(settings), DemoGenerator)


def test_readiness_reports_missing_model(tmp_path: Path) -> None:
    settings = Settings(project(tmp_path), backend="mlx", ocr_enabled=False)
    assert not runtime.check_readiness(settings)["model_ready"]


def test_check_cli_needs_no_telegram_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project(tmp_path)
    monkeypatch.setenv("VET_OCR_ENABLED", "false")
    monkeypatch.setattr(sys, "argv", ["vet-bot", "--project-root", str(tmp_path), "--check"])
    with pytest.raises(SystemExit) as exc:
        runtime.main()
    assert exc.value.code == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "demo"


def test_startup_without_token_is_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["vet-bot", "--project-root", str(project(tmp_path))])
    with pytest.raises(SystemExit, match="TELEGRAM_BOT_TOKEN"):
        runtime.main()


def test_service_composition_and_close(tmp_path: Path) -> None:
    async def scenario() -> None:
        service = runtime.create_service(Settings(project(tmp_path), ocr_enabled=False))
        assert service.mode_notice.startswith("Демонстрационный")
        await service.close()

    asyncio.run(scenario())


def test_manifest_check_does_not_claim_model_was_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from veterinary_helper.llm import MLXGenerator

    monkeypatch.setattr(MLXGenerator, "validate_artifacts", lambda self: tmp_path)
    settings = Settings(project(tmp_path), backend="mlx", ocr_enabled=False)
    report = runtime.check_readiness(settings)
    assert report["artifacts_valid"] is True
    assert report["model_ready"] is None
    assert report["model_loaded"] is False
    assert report["model_status"] == "artifacts_valid_not_loaded"
    monkeypatch.setattr(MLXGenerator, "load", lambda self: None)
    report = runtime.check_readiness(settings, load_model=True)
    assert report["model_loaded"] is True
    assert report["model_ready"] is True
