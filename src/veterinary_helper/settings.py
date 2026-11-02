"""Настройки из переменных окружения без чтения секретов при импорте.

.env сам по себе не загружается: переменные задаёт вызывающее окружение.
Корень проекта передаётся явно либо через VET_PROJECT_ROOT.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Пути проекта и секреты; токены исключены из repr."""

    project_root: Path
    telegram_bot_token: str | None = field(default=None, repr=False)
    hf_token: str | None = field(default=None, repr=False)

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
        return cls(
            project_root=resolved,
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
            hf_token=os.getenv("HF_TOKEN") or None,
        )
