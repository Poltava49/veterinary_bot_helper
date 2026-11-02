"""Будущая маршрутизация: текст или OCR → guardrails → модель → проверка ответа.

Здесь будут объединены обработка пользовательского контекста, отказов и ошибок.
До реализации всех проверок модуль не возвращает ответы модели.
"""

from pathlib import Path


def process_text(text: str, *, history: list[dict[str, str]] | None = None) -> str:
    """Обработать русский текст с проверками темы и безопасности."""
    raise NotImplementedError("Текстовый pipeline и проверки ещё не реализованы.")


def process_image(image: Path, *, caption: str = "") -> str:
    """Распознать текст документа и передать его в проверяемый pipeline."""
    raise NotImplementedError("OCR pipeline и проверка результатов ещё не реализованы.")
