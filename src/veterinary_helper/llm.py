"""Интерфейс генерации для Qwen3-4B-Instruct-2507 с MLX LoRA.

MLX загружается только будущей реализацией backend, а не при импорте пакета.
Модель зрения здесь не предусмотрена: изображения обрабатывает OCR.
"""

from typing import Protocol


class TextGenerator(Protocol):
    """Контракт backend, который использует общий pipeline."""

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Сгенерировать ответ по сообщениям в штатном chat template модели."""
        ...
