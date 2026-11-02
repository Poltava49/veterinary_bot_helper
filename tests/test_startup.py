"""The scaffold can be inspected without optional runtimes or network access."""

import builtins
import importlib
import pkgutil
import socket
from types import ModuleType
from typing import Any

import pytest

import veterinary_helper
from veterinary_helper import bot


def test_importing_modules_needs_no_optional_runtime_or_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__
    optional_roots = {"mlx", "mlx_lm", "torch", "transformers", "aiogram", "pytesseract"}

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> ModuleType:
        if name.split(".", 1)[0] in optional_roots:
            raise AssertionError(f"Optional runtime imported during startup: {name}")
        return original_import(name, *args, **kwargs)

    def forbid_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Importing the package must not open network connections")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(socket, "socket", forbid_network)
    monkeypatch.setattr(socket, "create_connection", forbid_network)

    # Reload also validates modules already imported by other tests.
    importlib.reload(veterinary_helper)
    for module in pkgutil.walk_packages(veterinary_helper.__path__, prefix="veterinary_helper."):
        importlib.reload(importlib.import_module(module.name))


def test_unimplemented_bot_exits_with_actionable_message() -> None:
    with pytest.raises(SystemExit) as exc_info:
        bot.main()

    assert isinstance(exc_info.value.code, str)
    assert "пока не реализован" in exc_info.value.code
    assert "README.md" in exc_info.value.code
