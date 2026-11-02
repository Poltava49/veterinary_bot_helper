"""Настройки из переменных окружения без чтения секретов при импорте.

.env сам по себе не загружается: переменные задаёт вызывающее окружение.
Корень проекта передаётся явно либо через VET_PROJECT_ROOT.
"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Пути проекта и секреты; токены исключены из repr."""

    project_root: Path
    telegram_bot_token: str | None = field(default=None, repr=False)
    hf_token: str | None = field(default=None, repr=False)
    backend: str = "demo"
    allow_base_model: bool = False
    adapter_dir: Path | None = None
    ocr_enabled: bool = True
    allowed_user_ids: frozenset[int] = frozenset()
    max_tokens: int = 1024
    max_context_tokens: int = 4096
    generation_timeout_seconds: float = 60

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def configs_dir(self) -> Path:
        return self.project_root / "configs"

    @classmethod
    def from_env(cls, project_root: str | Path | None = None) -> "Settings":
        """Загрузить настройки без создания каталогов и сетевых операций."""
        root = project_root if project_root is not None else os.getenv("VET_PROJECT_ROOT")
        if root is None or not str(root).strip():
            raise ValueError("Задайте project_root или переменную VET_PROJECT_ROOT.")
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError(f"Корень проекта не существует: {resolved}")
        backend = os.getenv("VET_BACKEND", "demo").strip()
        if backend not in {"demo", "mlx"}:
            raise ValueError("VET_BACKEND должен быть demo или mlx.")
        adapter = os.getenv("VET_ADAPTER_DIR", "").strip()
        allowed = os.getenv("VET_ALLOWED_USER_IDS", "").strip()
        try:
            allowed_ids = frozenset(
                int(value.strip()) for value in allowed.split(",") if value.strip()
            )
        except ValueError:
            raise ValueError(
                "VET_ALLOWED_USER_IDS должен содержать числовые Telegram user ID."
            ) from None
        if any(value <= 0 for value in allowed_ids):
            raise ValueError("Telegram user ID должен быть положительным.")
        max_tokens = _integer("VET_MAX_TOKENS", 1024, 32, 2048)
        context_tokens = _integer("VET_MAX_CONTEXT_TOKENS", 4096, 512, 8192)
        if context_tokens < max_tokens + 128:
            raise ValueError("Лимит контекста должен включать ответ и минимум 128 токенов входа.")
        try:
            timeout = float(os.getenv("VET_GENERATION_TIMEOUT_SECONDS", "60"))
        except ValueError:
            raise ValueError("VET_GENERATION_TIMEOUT_SECONDS должен быть числом.") from None
        if not math.isfinite(timeout) or not 1 <= timeout <= 120:
            raise ValueError("VET_GENERATION_TIMEOUT_SECONDS должен быть от 1 до 120.")
        return cls(
            project_root=resolved,
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
            hf_token=os.getenv("HF_TOKEN") or None,
            backend=backend,
            allow_base_model=_boolean("VET_ALLOW_BASE_MODEL", False),
            adapter_dir=(resolved / adapter).resolve() if adapter else None,
            ocr_enabled=_boolean("VET_OCR_ENABLED", True),
            allowed_user_ids=allowed_ids,
            max_tokens=max_tokens,
            max_context_tokens=context_tokens,
            generation_timeout_seconds=timeout,
        )


def _boolean(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} должен быть true или false.")
    return value == "true"


def _integer(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f"{name} должен быть целым числом.") from None
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} должен быть от {minimum} до {maximum}.")
    return value
