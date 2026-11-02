"""Launchd management contracts with no real launchctl or network calls."""

import json
import plistlib
import subprocess
from pathlib import Path
from typing import Any

import pytest

from veterinary_helper import macos_service as service


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project with spaces"
    (root / ".vet_bot/bin").mkdir(parents=True)
    interpreter = root / ".vet_bot/bin/python"
    interpreter.write_text("placeholder interpreter")
    interpreter.chmod(0o700)
    (root / "configs").mkdir()
    (root / "configs/system_prompt.txt").write_text("Ветеринарный помощник")
    (root / "pyproject.toml").write_text("[project]\nname='vet-test'\n")
    (root / ".env").write_text("TELEGRAM_BOT_TOKEN=SECRET-project-token\n")
    return root


@pytest.fixture
def manager(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> service.ServiceManager:
    monkeypatch.setattr(service.sys, "platform", "darwin")
    return service.ServiceManager(project, home=tmp_path / "home", uid=123)


@pytest.fixture
def launchctl(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        "loaded": False,
        "calls": [],
        "output": "state = running\npid = 321\nlast exit code = 0\nSECRET-ignored = token\n",
        "failure": None,
    }

    def invoke(*arguments: str) -> subprocess.CompletedProcess[str]:
        state["calls"].append(arguments)
        if state["failure"] == arguments[0]:
            return subprocess.CompletedProcess(arguments, 5, "SECRET-stdout", "SECRET-stderr")
        if arguments[0] == "print":
            return subprocess.CompletedProcess(
                arguments, 0 if state["loaded"] else 113, state["output"], "SECRET-stderr"
            )
        if arguments[0] == "bootstrap":
            state["loaded"] = True
        elif arguments[0] == "bootout":
            state["loaded"] = False
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr(service, "_launchctl", invoke)
    return state


def test_plist_uses_exact_argument_paths_and_contains_no_credentials(project: Path) -> None:
    document = service.build_plist(project)
    assert document["Label"] == service.LABEL
    assert document["ProgramArguments"] == [
        str(project / ".vet_bot/bin/python"),
        "-m",
        "veterinary_helper.service_runtime",
        "--project-root",
        str(project),
    ]
    assert document["WorkingDirectory"] == str(project)
    assert document["RunAtLoad"] is True
    assert document["KeepAlive"] is True
    assert document["ThrottleInterval"] >= 30
    assert document["StandardOutPath"] == document["StandardErrorPath"] == "/dev/null"
    serialized = plistlib.dumps(document)
    assert b"SECRET" not in serialized
    assert b"TELEGRAM_BOT_TOKEN" not in serialized
    assert b"/opt/homebrew/bin" in serialized


def test_install_is_private_and_never_starts_polling(
    manager: service.ServiceManager, launchctl: dict[str, Any]
) -> None:
    manager.install()
    assert manager.plist_path.is_file()
    assert manager.plist_path.stat().st_mode & 0o777 == 0o600
    assert not any(call[0] in {"bootstrap", "kickstart"} for call in launchctl["calls"])
    first = manager.plist_path.read_bytes()
    manager.install()
    assert manager.plist_path.read_bytes() == first


@pytest.mark.parametrize("field", ["Label", "WorkingDirectory", "ProgramArguments"])
def test_foreign_configuration_is_not_overwritten_or_removed(
    manager: service.ServiceManager, launchctl: dict[str, Any], field: str
) -> None:
    manager.install()
    document = plistlib.loads(manager.plist_path.read_bytes())
    document[field] = ["/foreign/python"] if field == "ProgramArguments" else "foreign"
    original = plistlib.dumps(document)
    manager.plist_path.write_bytes(original)
    for operation in (manager.install, manager.start, manager.stop, manager.uninstall):
        with pytest.raises(service.ServiceError):
            operation()
        assert manager.plist_path.read_bytes() == original
    assert not any(call[0] in {"bootstrap", "bootout"} for call in launchctl["calls"])


def test_start_bootstraps_once_without_restarting_live_process(
    manager: service.ServiceManager, launchctl: dict[str, Any]
) -> None:
    manager.install()
    manager.start()
    manager.start()
    mutations = [call for call in launchctl["calls"] if call[0] != "print"]
    assert mutations == [
        ("enable", manager.target),
        ("bootstrap", manager.domain, str(manager.plist_path)),
    ]
    assert launchctl["loaded"]


def test_stop_prevents_restarts_and_uninstall_removes_owned_configuration(
    manager: service.ServiceManager, launchctl: dict[str, Any]
) -> None:
    manager.install()
    manager.start()
    manager.stop()
    assert not launchctl["loaded"]
    assert manager.plist_path.exists()
    assert ("bootout", manager.target) in launchctl["calls"]
    disable = launchctl["calls"].index(("disable", manager.target))
    bootout = launchctl["calls"].index(("bootout", manager.target))
    assert disable < bootout
    manager.stop()
    manager.uninstall()
    assert not manager.plist_path.exists()
    assert sum(call[0] == "bootout" for call in launchctl["calls"]) == 1


def test_status_only_exposes_allowlisted_operational_fields(
    manager: service.ServiceManager, launchctl: dict[str, Any]
) -> None:
    manager.install()
    report = manager.status()
    assert report["installed"] is True
    assert report["loaded"] is False
    launchctl["loaded"] = True
    report = manager.status()
    assert report["loaded"] is True
    assert report["state"] == "running"
    assert report["pid"] == 321
    assert report["last_exit_code"] == 0
    assert "SECRET" not in json.dumps(report)


def test_status_does_not_treat_permission_failure_as_absent(
    manager: service.ServiceManager, launchctl: dict[str, Any]
) -> None:
    manager.install()
    launchctl["failure"] = "print"
    with pytest.raises(service.ServiceError) as error:
        manager.status()
    assert "SECRET" not in str(error.value)


@pytest.mark.parametrize("operation", ["enable", "bootstrap", "disable", "bootout"])
def test_command_errors_do_not_leak_output_or_destroy_registration(
    manager: service.ServiceManager, launchctl: dict[str, Any], operation: str
) -> None:
    manager.install()
    launchctl["loaded"] = operation in {"disable", "bootout"}
    launchctl["failure"] = operation
    with pytest.raises(service.ServiceError) as error:
        (manager.uninstall if operation in {"disable", "bootout"} else manager.start)()
    assert "SECRET" not in str(error.value)
    assert manager.plist_path.exists()


def test_non_macos_is_rejected_without_running_commands(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launchctl: dict[str, Any]
) -> None:
    monkeypatch.setattr(service.sys, "platform", "linux")
    with pytest.raises(service.ServiceError):
        service.ServiceManager(project, home=tmp_path / "home", uid=123)
    assert launchctl["calls"] == []


def test_missing_interpreter_blocks_installation(
    manager: service.ServiceManager, project: Path, launchctl: dict[str, Any]
) -> None:
    (project / ".vet_bot/bin/python").unlink()
    with pytest.raises(service.ServiceError):
        manager.install()
    assert not manager.plist_path.exists()
    assert not any(call[0] == "bootstrap" for call in launchctl["calls"])


def test_existing_live_configuration_is_not_silently_replaced(
    manager: service.ServiceManager, launchctl: dict[str, Any]
) -> None:
    manager.install()
    document = plistlib.loads(manager.plist_path.read_bytes())
    document["ThrottleInterval"] = 60
    original = plistlib.dumps(document)
    manager.plist_path.write_bytes(original)
    launchctl["loaded"] = True
    with pytest.raises(service.ServiceError):
        manager.install()
    assert manager.plist_path.read_bytes() == original
    assert not any(call[0] == "bootout" for call in launchctl["calls"])


def test_symlink_registration_is_never_followed(
    manager: service.ServiceManager, tmp_path: Path, launchctl: dict[str, Any]
) -> None:
    target = tmp_path / "foreign.plist"
    target.write_bytes(plistlib.dumps(service.build_plist(manager.project_root)))
    manager.plist_path.parent.mkdir(parents=True)
    manager.plist_path.symlink_to(target)
    with pytest.raises(service.ServiceError):
        manager.uninstall()
    assert manager.plist_path.is_symlink()
    assert target.is_file()
    assert launchctl["calls"] == []


def test_corrupt_registration_is_preserved_for_manual_repair(
    manager: service.ServiceManager, launchctl: dict[str, Any]
) -> None:
    manager.plist_path.parent.mkdir(parents=True)
    manager.plist_path.write_text("SECRET-broken-plist")
    with pytest.raises(service.ServiceError) as error:
        manager.install()
    assert "SECRET" not in str(error.value)
    assert manager.plist_path.read_text() == "SECRET-broken-plist"
    assert launchctl["calls"] == []


@pytest.mark.parametrize("error", [OSError("SECRET"), subprocess.TimeoutExpired("SECRET", 1)])
def test_launchctl_wrapper_sanitizes_failures_and_uses_no_shell(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fail(arguments: list[str], **kwargs: Any) -> None:
        calls.append((arguments, kwargs))
        raise error

    monkeypatch.setattr(service.subprocess, "run", fail)
    with pytest.raises(service.ServiceError) as caught:
        service._launchctl("print", "gui/123/com.veterinary-helper.bot")
    assert "SECRET" not in str(caught.value)
    assert calls[0][0] == ["/bin/launchctl", "print", "gui/123/com.veterinary-helper.bot"]
    assert not calls[0][1].get("shell", False)
    assert calls[0][1]["timeout"] > 0


def test_readiness_uses_project_configuration_without_launching_process(
    manager: service.ServiceManager,
    monkeypatch: pytest.MonkeyPatch,
    launchctl: dict[str, Any],
) -> None:
    from veterinary_helper import runtime

    seen: list[Any] = []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SECRET-stale-shell-token")
    monkeypatch.setenv("PATH", "bad-shell-path")

    def inspect(settings: Any) -> dict[str, object]:
        seen.append(settings)
        return {"artifacts_valid": True, "ocr_ready": True, "telegram_token_configured": True}

    monkeypatch.setattr(runtime, "check_readiness", inspect)
    result = manager.check()
    assert seen[0].project_root == manager.project_root
    assert seen[0].telegram_bot_token == "SECRET-project-token"
    assert service.os.environ["PATH"] == service.SERVICE_PATH
    assert "SECRET" not in json.dumps(result)
    assert not manager.plist_path.exists()
    assert launchctl["calls"] == []


def test_cli_readiness_failure_exits_nonzero_without_secrets(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(service.sys, "platform", "darwin")
    monkeypatch.setattr(
        service.ServiceManager,
        "check",
        lambda self: {
            "artifacts_valid": True,
            "ocr_ready": True,
            "telegram_token_configured": False,
        },
    )
    with pytest.raises(SystemExit) as error:
        service.main(["--project-root", str(project), "check"])
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out)["telegram_token_configured"] is False


def test_cli_os_error_is_sanitized(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service.sys, "platform", "darwin")

    def fail(self: Any) -> None:
        raise OSError("SECRET-path-and-token")

    monkeypatch.setattr(service.ServiceManager, "install", fail)
    with pytest.raises(SystemExit) as error:
        service.main(["--project-root", str(project), "install"])
    assert "SECRET" not in str(error.value)
