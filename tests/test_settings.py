"""Configuration precedence, isolation and protection of credential values."""

from pathlib import Path

import pytest

from veterinary_helper.settings import Settings


@pytest.fixture(autouse=True)
def clean_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must neither consume developer credentials nor depend on their paths."""
    for name in ("VET_PROJECT_ROOT", "TELEGRAM_BOT_TOKEN", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def test_explicit_root_takes_priority_over_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    monkeypatch.setenv("VET_PROJECT_ROOT", str(tmp_path / "wrong-environment-root"))

    settings = Settings.from_env(explicit)

    assert settings.project_root == explicit.resolve()


def test_environment_root_and_derived_paths_do_not_create_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VET_PROJECT_ROOT", str(tmp_path))

    settings = Settings.from_env()

    assert settings.project_root == tmp_path.resolve()
    assert settings.data_dir == tmp_path / "data"
    assert settings.artifacts_dir == tmp_path / "artifacts"
    assert settings.configs_dir == tmp_path / "configs"
    assert list(tmp_path.iterdir()) == []


def test_relative_root_is_resolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(tmp_path)

    assert Settings.from_env("project").project_root == project.resolve()


@pytest.mark.parametrize("root", [None, "", "   "])
def test_missing_or_blank_root_is_rejected(root: str | None) -> None:
    with pytest.raises(ValueError, match="project_root"):
        Settings.from_env(root)


@pytest.mark.parametrize("root", ["", "   "])
def test_blank_environment_root_is_rejected(root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VET_PROJECT_ROOT", root)

    with pytest.raises(ValueError, match="project_root"):
        Settings.from_env()


def test_invalid_explicit_root_does_not_fall_back_to_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VET_PROJECT_ROOT", str(tmp_path))

    with pytest.raises(ValueError):
        Settings.from_env(tmp_path / "missing")


def test_file_cannot_be_used_as_project_root(tmp_path: Path) -> None:
    file = tmp_path / "not-a-directory"
    file.write_text("example", encoding="utf-8")

    with pytest.raises(ValueError):
        Settings.from_env(file)


def test_credentials_are_available_but_not_exposed_in_repr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    telegram_value = "unit-test-telegram-placeholder"
    huggingface_value = "unit-test-huggingface-placeholder"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", telegram_value)
    monkeypatch.setenv("HF_TOKEN", huggingface_value)

    settings = Settings.from_env(tmp_path)

    assert settings.telegram_bot_token == telegram_value
    assert settings.hf_token == huggingface_value
    assert telegram_value not in repr(settings)
    assert huggingface_value not in repr(settings)
    assert "telegram_bot_token" not in repr(settings)
    assert "hf_token" not in repr(settings)


@pytest.mark.parametrize("value", [None, ""])
def test_absent_or_empty_credentials_are_optional(
    value: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is not None:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", value)
        monkeypatch.setenv("HF_TOKEN", value)

    settings = Settings.from_env(tmp_path)

    assert settings.telegram_bot_token is None
    assert settings.hf_token is None


def test_dotenv_file_is_not_implicitly_consumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=local-file-placeholder\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert Settings.from_env(tmp_path).telegram_bot_token is None
