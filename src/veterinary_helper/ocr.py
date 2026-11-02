"""Bounded local OCR for document images, with mandatory user confirmation.

Pillow, pytesseract and the Tesseract process are used only on explicit calls.
This module does not interpret photographs of animals or radiographs.
"""

import importlib
import math
import shutil

# Fixed local Tesseract arguments only; shell execution is never used.
import subprocess  # nosec B404
import tempfile
import warnings
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import Any


@dataclass(frozen=True)
class OCRResult:
    """Recognized text is untrusted until the user confirms it.

    ``confidence`` is Tesseract's mean word score (0–100), not the probability
    that clinical values or drug names are correct.
    """

    text: str
    confidence: float
    needs_confirmation: bool = True


class OCRError(Exception):
    """An error code and a safe Russian message, without paths or raw errors."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _pytesseract() -> ModuleType:
    try:
        return importlib.import_module("pytesseract")
    except ImportError:
        raise OCRError(
            "unavailable", "Распознавание документов пока недоступно. Пришлите текст сообщением."
        ) from None


@dataclass
class TesseractOCR:
    """Decode one bounded JPEG/PNG/WebP image and run ``rus+eng`` OCR."""

    max_bytes: int = 10_000_000
    max_pixels: int = 20_000_000
    timeout_seconds: float = 20
    max_text_chars: int = 6000
    min_confidence: float = 40
    _ready: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if min(self.max_bytes, self.max_pixels, self.max_text_chars) <= 0:
            raise ValueError("OCR size limits must be positive")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("OCR timeout must be positive and finite")
        if not math.isfinite(self.min_confidence) or not 0 <= self.min_confidence <= 100:
            raise ValueError("OCR confidence must be between 0 and 100")

    def check_ready(self) -> None:
        """Check the local executable and both languages, with a bounded wait."""
        if self._ready:
            return
        _pytesseract()
        executable = shutil.which("tesseract")
        if executable is None:
            raise OCRError(
                "unavailable",
                "Распознавание документов пока недоступно. Пришлите текст сообщением.",
            )
        try:
            # Resolved local binary with fixed arguments, never user-supplied commands.
            result = subprocess.run(  # nosec B603
                [executable, "--list-langs"],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise OCRError(
                "unavailable", "Распознавание документов временно недоступно. Попробуйте позже."
            ) from None
        languages = set(result.stdout.splitlines())
        if result.returncode != 0 or not {"rus", "eng"}.issubset(languages):
            raise OCRError(
                "languages", "Распознавание русского и английского текста пока не настроено."
            )
        self._ready = True

    def _read_payload(self, image: Path) -> bytes:
        try:
            if image.stat().st_size > self.max_bytes:
                raise OCRError(
                    "size", "Изображение слишком большое. Пришлите файл меньшего размера."
                )
            with image.open("rb") as stream:
                payload = stream.read(self.max_bytes + 1)
        except OSError:
            raise OCRError(
                "file", "Не удалось прочитать изображение. Пришлите его ещё раз."
            ) from None
        if len(payload) > self.max_bytes:
            raise OCRError("size", "Изображение слишком большое. Пришлите файл меньшего размера.")
        if not payload:
            raise OCRError("file", "Файл пуст. Пришлите изображение документа.")
        return payload

    def _prepare(self, payload: bytes, target: Path) -> None:
        try:
            from PIL import Image, ImageOps, UnidentifiedImageError
        except ImportError:
            raise OCRError(
                "unavailable",
                "Распознавание документов пока недоступно. Пришлите текст сообщением.",
            ) from None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(payload)) as source:
                    if source.format not in {"JPEG", "PNG", "WEBP"}:
                        raise OCRError("format", "Пришлите документ в формате JPEG, PNG или WebP.")
                    if source.width * source.height > self.max_pixels:
                        raise OCRError(
                            "pixels", "Разрешение изображения слишком большое. Уменьшите его."
                        )
                    if getattr(source, "n_frames", 1) != 1:
                        raise OCRError("frames", "Пришлите одну неподвижную страницу документа.")
                    # EXIF correction precedes OCR; no guessing of clinical text or numbers.
                    with (
                        ImageOps.exif_transpose(source) as oriented,
                        oriented.convert("RGBA") as rgba,
                        Image.new("RGBA", rgba.size, "white") as background,
                    ):
                        background.alpha_composite(rgba)
                        with background.convert("RGB") as prepared:
                            prepared.save(target, format="PNG")
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise OCRError(
                "pixels", "Разрешение изображения слишком большое. Уменьшите его."
            ) from None
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
            raise OCRError(
                "format", "Не удалось открыть изображение. Пришлите целый файл JPEG, PNG или WebP."
            ) from None

    def extract(self, image: Path) -> OCRResult:
        """Recognize one image; all temporary files are deleted on every exit."""
        payload = self._read_payload(image)
        with tempfile.TemporaryDirectory(prefix="vet-ocr-") as directory:
            prepared = Path(directory) / "document.png"
            self._prepare(payload, prepared)
            self.check_ready()
            runtime = _pytesseract()
            try:
                data = runtime.image_to_data(
                    str(prepared),
                    lang="rus+eng",
                    config="--psm 3",
                    output_type=runtime.Output.DICT,
                    timeout=self.timeout_seconds,
                )
            except (OSError, runtime.TesseractError, runtime.TesseractNotFoundError):
                raise OCRError(
                    "unavailable",
                    "Не удалось распознать документ. Попробуйте позже или введите текст.",
                ) from None
            except RuntimeError:
                raise OCRError(
                    "timeout",
                    "Не удалось распознать документ вовремя. Пришлите отдельную страницу.",
                ) from None
            return self._result(data)

    def _result(self, data: Any) -> OCRResult:
        """Validate Tesseract output and preserve its line grouping."""
        keys = ("text", "conf", "block_num", "par_num", "line_num")
        if not isinstance(data, dict) or any(not isinstance(data.get(key), list) for key in keys):
            raise OCRError(
                "result", "Не удалось прочитать текст документа. Пришлите более чёткий снимок."
            )
        size = len(data["text"])
        if any(len(data[key]) != size for key in keys):
            raise OCRError(
                "result", "Не удалось прочитать текст документа. Пришлите более чёткий снимок."
            )
        lines: list[list[str]] = []
        previous_line: tuple[object, ...] | None = None
        scores: list[float] = []
        for index in range(size):
            raw_word = data["text"][index]
            if not isinstance(raw_word, str):
                continue
            word = " ".join(raw_word.split())
            if not word:
                continue
            try:
                score = float(data["conf"][index])
            except (TypeError, ValueError, OverflowError):
                raise OCRError("result", "Не удалось оценить читаемость документа.") from None
            if not math.isfinite(score) or not 0 <= score <= 100:
                raise OCRError("result", "Не удалось оценить читаемость документа.")
            line = tuple(data[key][index] for key in ("block_num", "par_num", "line_num"))
            if line != previous_line:
                lines.append([])
                previous_line = line
            lines[-1].append(word)
            scores.append(score)
        text = "\n".join(" ".join(line) for line in lines)
        if len(text) < 5 or sum(character.isalpha() for character in text) < 3 or not scores:
            raise OCRError(
                "empty",
                "Не удалось найти читаемый текст. Пришлите чёткое фото документа; "
                "фото животных и рентгенов не анализируются.",
            )
        if len(text) > self.max_text_chars:
            raise OCRError(
                "text_size", "В документе слишком много текста. Пришлите отдельный фрагмент."
            )
        confidence = sum(scores) / len(scores)
        if confidence < self.min_confidence:
            raise OCRError(
                "quality",
                "Текст распознан ненадёжно. Пришлите более чёткое фото или введите текст.",
            )
        return OCRResult(text=text, confidence=confidence)


def extract_text(image: Path) -> str:
    """Compatibility helper; callers must still request confirmation of this text."""
    return TesseractOCR().extract(image).text
