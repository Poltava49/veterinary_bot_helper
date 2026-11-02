"""Manage the local macOS bot service without putting credentials in launchd."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import plistlib
import re

# Only fixed launchctl executable and shell-free argument lists are used below.
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LABEL = "com.veterinary-helper.bot"
SERVICE_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


class ServiceError(RuntimeError):
    """An actionable message without subprocess output or credentials."""


def build_plist(project_root: Path) -> dict[str, object]:
    """Produce a configuration for an explicitly enabled, continuous service."""
    root = project_root.expanduser().resolve()
    return {
        "Label": LABEL,
        "ProgramArguments": [
            str(root / ".vet_bot/bin/python"),
            "-m",
            "veterinary_helper.service_runtime",
            "--project-root",
            str(root),
        ],
        "WorkingDirectory": str(root),
        "EnvironmentVariables": {"PATH": SERVICE_PATH},
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "ExitTimeOut": 120,
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": "/dev/null",
        "Umask": 0o077,
    }


def _launchctl(*arguments: str) -> subprocess.CompletedProcess[str]:
    try:
        # Fixed executable, argument list, no shell; output is never relayed verbatim.
        return subprocess.run(  # nosec B603
            ["/bin/launchctl", *arguments],
            capture_output=True,
            text=True,
            timeout=130,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ServiceError("launchctl недоступен или не завершил операцию вовремя.") from exc


def parse_status(output: str) -> dict[str, object]:
    """Read only allowlisted fields; launchctl output can contain environment values."""
    result: dict[str, object] = {"loaded": True, "state": "unknown"}
    match = re.search(r"^\s*state = ([a-z -]+)\s*$", output, re.MULTILINE)
    states = {"running", "waiting", "not running", "exited", "spawn scheduled", "spawn failed"}
    if match and match.group(1) in states:
        result["state"] = match.group(1)
    for field, key in (("pid", "pid"), ("last exit code", "last_exit_code")):
        number = re.search(rf"^\s*{field} = (-?\d+)\s*$", output, re.MULTILINE)
        if number:
            result[key] = int(number.group(1))
    return result


class ServiceManager:
    """Manage one fixed service label; refuse to adopt another project's service."""

    project_root: Path
    plist_path: Path
    domain: str
    target: str

    def __init__(
        self, project_root: Path, *, home: Path | None = None, uid: int | None = None
    ) -> None:
        if sys.platform != "darwin":
            raise ServiceError("Управление launchd доступно только на macOS.")
        self.project_root = project_root.expanduser().resolve()
        self.plist_path = (home or Path.home()) / "Library/LaunchAgents" / f"{LABEL}.plist"
        self.domain = f"gui/{os.getuid() if uid is None else uid}"
        self.target = f"{self.domain}/{LABEL}"

    def _validate_project(self) -> None:
        executable = self.project_root / ".vet_bot/bin/python"
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ServiceError("Не найден исполняемый Python проекта: .vet_bot/bin/python.")
        for relative in ("pyproject.toml", "configs/system_prompt.txt"):
            if not (self.project_root / relative).is_file():
                raise ServiceError("Укажите корневую директорию настроенного проекта бота.")

    def _owned_plist(self) -> dict[str, Any]:
        if self.plist_path.is_symlink():
            raise ServiceError("Отказ: файл launchd является символической ссылкой.")
        try:
            with self.plist_path.open("rb") as stream:
                existing = plistlib.load(stream)
        except (OSError, plistlib.InvalidFileException, ValueError) as exc:
            raise ServiceError("Конфигурация launchd отсутствует или повреждена.") from exc
        expected = build_plist(self.project_root)
        if not isinstance(existing, dict) or any(
            existing.get(key) != expected[key]
            for key in ("Label", "WorkingDirectory", "ProgramArguments")
        ):
            raise ServiceError("Отказ: конфигурация launchd принадлежит другому проекту.")
        return existing

    def status(self) -> dict[str, object]:
        installed = self.plist_path.exists() or self.plist_path.is_symlink()
        if installed:
            self._owned_plist()
        process = _launchctl("print", self.target)
        if process.returncode in (3, 113):
            return {"installed": installed, "loaded": False, "state": "stopped"}
        if process.returncode:
            raise ServiceError("Не удалось проверить сервис в launchd текущего пользователя.")
        return {"installed": installed, **parse_status(process.stdout)}

    def install(self) -> dict[str, object]:
        """Write the plist only; start is the explicit activation step for this login."""
        self._validate_project()
        expected = build_plist(self.project_root)
        existing = self._owned_plist() if self.plist_path.exists() else None
        current = self.status()
        if current["loaded"]:
            if existing != expected:
                raise ServiceError(
                    "Сервис уже загружен; остановите его перед изменением конфигурации."
                )
            return {"installed": True, "changed": False, "loaded": True}
        self.plist_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, filename = tempfile.mkstemp(prefix=f".{LABEL}.", dir=self.plist_path.parent)
        temporary = Path(filename)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                os.fchmod(stream.fileno(), 0o600)
                plistlib.dump(expected, stream, sort_keys=True)
            temporary.replace(self.plist_path)
        finally:
            temporary.unlink(missing_ok=True)
        return {"installed": True, "changed": existing != expected, "loaded": False}

    def start(self) -> dict[str, object]:
        self._validate_project()
        self._owned_plist()
        current = self.status()
        if current["loaded"]:
            return current
        if _launchctl("enable", self.target).returncode:
            raise ServiceError("Не удалось разрешить запуск сервиса в launchd.")
        if _launchctl("bootstrap", self.domain, str(self.plist_path)).returncode:
            raise ServiceError("Не удалось запустить сервис. Проверьте status и локальный журнал.")
        return self.status()

    def stop(self) -> dict[str, object]:
        self._owned_plist()
        if _launchctl("disable", self.target).returncode:
            raise ServiceError("Не удалось отключить повторный запуск сервиса в launchd.")
        if self.status()["loaded"]:
            result = _launchctl("bootout", self.target)
            if result.returncode not in (0, 3, 113):
                raise ServiceError("Не удалось остановить сервис в launchd.")
        return self.status()

    def uninstall(self) -> dict[str, object]:
        """Remove only this project's registration; preserve model, secrets and logs."""
        self.stop()
        self.plist_path.unlink()
        return {"installed": False, "loaded": False, "state": "stopped"}

    def check(self) -> dict[str, object]:
        self._validate_project()
        from veterinary_helper.runtime import check_readiness, load_settings

        # Match the runner's project-local dotenv precedence, never copy it to launchd.
        dotenv = importlib.import_module("dotenv")
        dotenv.load_dotenv(self.project_root / ".env", override=True)
        os.environ["PATH"] = SERVICE_PATH
        return check_readiness(load_settings(self.project_root))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Локальный Telegram-бот: управление launchd")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "action", choices=("check", "install", "start", "stop", "status", "uninstall")
    )
    args = parser.parse_args(argv)
    try:
        manager = ServiceManager(args.project_root)
        action = getattr(manager, args.action)
        report = action()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.action == "check" and not (
            report["artifacts_valid"]
            and report["ocr_ready"]
            and report["telegram_token_configured"]
        ):
            raise SystemExit(1)
    except ServiceError as exc:
        raise SystemExit(str(exc)) from None
    except (OSError, ValueError, ImportError):
        raise SystemExit("Проверьте зависимости, доступ к файлам и конфигурацию проекта.") from None


if __name__ == "__main__":
    main()
