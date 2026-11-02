"""Document decoding and OCR boundaries, without a Tesseract installation."""

import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from veterinary_helper import ocr
from veterinary_helper.ocr import OCRError, OCRResult, TesseractOCR


def image_file(
    tmp_path: Path, *, image_format: str = "PNG", size: tuple[int, int] = (200, 100)
) -> Path:
    path = tmp_path / "untrusted-extension.dat"
    with Image.new("RGB", size, "white") as image:
        image.save(path, format=image_format)
    return path


def recognition_data() -> dict[str, list[Any]]:
    return {
        "text": ["", "Гемоглобин", "120", "г/л", "WBC", "12.3"],
        "conf": [-1, 95, 84, 91, 98, 87],
        "block_num": [0, 1, 1, 1, 1, 1],
        "par_num": [0, 1, 1, 1, 1, 1],
        "line_num": [0, 1, 1, 1, 2, 2],
    }


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> Any:
    import pytesseract

    monkeypatch.setattr(TesseractOCR, "check_ready", lambda self: None)
    monkeypatch.setattr(pytesseract, "image_to_data", lambda *args, **kwargs: recognition_data())
    return pytesseract


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP"])
def test_document_format_is_read_from_bytes_and_text_requires_confirmation(
    tmp_path: Path, runtime: Any, image_format: str
) -> None:
    result = TesseractOCR().extract(image_file(tmp_path, image_format=image_format))
    assert result.text == "Гемоглобин 120 г/л\nWBC 12.3"
    assert result.confidence == 91
    assert result.needs_confirmation is True


def test_exif_rotation_is_applied_and_temporary_file_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime: Any
) -> None:
    source = tmp_path / "rotated.jpg"
    with Image.new("RGB", (200, 100), "white") as image:
        exif = image.getexif()
        exif[274] = 6
        image.save(source, exif=exif)
    prepared_paths: list[Path] = []

    def recognize(path: str, **kwargs: Any) -> dict[str, list[Any]]:
        prepared = Path(path)
        prepared_paths.append(prepared)
        with Image.open(prepared) as image:
            assert image.size == (100, 200)
            assert image.mode == "RGB"
        assert kwargs["lang"] == "rus+eng"
        assert kwargs["timeout"] == 7
        return recognition_data()

    monkeypatch.setattr(runtime, "image_to_data", recognize)
    TesseractOCR(timeout_seconds=7).extract(source)
    assert source.exists()
    assert prepared_paths
    assert all(not path.parent.exists() for path in prepared_paths)


def test_transparent_background_is_composited_on_white(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime: Any
) -> None:
    source = tmp_path / "transparent.png"
    with Image.new("RGBA", (30, 30), (0, 0, 0, 0)) as image:
        image.save(source)

    def recognize(path: str, **kwargs: Any) -> dict[str, list[Any]]:
        with Image.open(path) as image:
            assert image.getpixel((0, 0)) == (255, 255, 255)
        return recognition_data()

    monkeypatch.setattr(runtime, "image_to_data", recognize)
    TesseractOCR().extract(source)


@pytest.mark.parametrize("failure", ["timeout", "error", "missing"])
def test_temporary_file_removed_on_runtime_failure_and_errors_are_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime: Any, failure: str
) -> None:
    paths: list[Path] = []

    def recognize(path: str, **kwargs: Any) -> None:
        paths.append(Path(path))
        if failure == "timeout":
            raise RuntimeError("secret-path timeout")
        if failure == "missing":
            raise runtime.TesseractNotFoundError()
        raise runtime.TesseractError(1, "secret-path process failure")

    monkeypatch.setattr(runtime, "image_to_data", recognize)
    with pytest.raises(OCRError) as error:
        TesseractOCR().extract(image_file(tmp_path))
    assert error.value.code == ("timeout" if failure == "timeout" else "unavailable")
    assert "secret-path" not in str(error.value)
    assert all(not path.parent.exists() for path in paths)


@pytest.mark.parametrize("payload", [b"", b"not-a-real-image", b"%PDF-1.4\nmalicious.pdf"])
def test_empty_corrupt_and_nonimage_input_rejected(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "document.jpg"
    path.write_bytes(payload)
    with pytest.raises(OCRError) as error:
        TesseractOCR().extract(path)
    assert error.value.code in {"file", "format"}


def test_image_byte_and_pixel_limits_apply_before_ocr(tmp_path: Path) -> None:
    path = image_file(tmp_path)
    with pytest.raises(OCRError) as error:
        TesseractOCR(max_bytes=5).extract(path)
    assert error.value.code == "size"
    with pytest.raises(OCRError) as error:
        TesseractOCR(max_pixels=100).extract(path)
    assert error.value.code == "pixels"


def test_pillow_decompression_bomb_is_a_safe_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = image_file(tmp_path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(OCRError) as error:
        TesseractOCR().extract(path)
    assert error.value.code == "pixels"


def test_missing_file_and_unsupported_format(tmp_path: Path) -> None:
    with pytest.raises(OCRError) as error:
        TesseractOCR().extract(tmp_path / "secret-name.png")
    assert error.value.code == "file"
    assert "secret-name" not in str(error.value)
    with pytest.raises(OCRError) as error:
        TesseractOCR().extract(image_file(tmp_path, image_format="BMP"))
    assert error.value.code == "format"


def test_animated_image_rejected(tmp_path: Path) -> None:
    path = tmp_path / "animated.png"
    with (
        Image.new("RGB", (40, 40), "white") as first,
        Image.new("RGB", (40, 40), "black") as second,
    ):
        first.save(path, save_all=True, append_images=[second], duration=100)
    with pytest.raises(OCRError) as error:
        TesseractOCR().extract(path)
    assert error.value.code == "frames"


@pytest.mark.parametrize(
    ("text", "confidence", "code"),
    [
        ([], [], "empty"),
        (["12345"], [90], "empty"),
        (["Тест"], [90], "empty"),
        (["Лаборатория"], [10], "quality"),
        (["Лаборатория"], [float("nan")], "result"),
        (["Лаборатория"], ["wrong"], "result"),
        (["Лаборатория"], [-1], "result"),
    ],
)
def test_unreadable_or_invalid_ocr_never_reaches_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime: Any,
    text: list[str],
    confidence: list[Any],
    code: str,
) -> None:
    data = {
        "text": text,
        "conf": confidence,
        "block_num": [1] * len(text),
        "par_num": [1] * len(text),
        "line_num": [1] * len(text),
    }
    monkeypatch.setattr(runtime, "image_to_data", lambda *args, **kwargs: data)
    with pytest.raises(OCRError) as error:
        TesseractOCR().extract(image_file(tmp_path))
    assert error.value.code == code


@pytest.mark.parametrize("data", [None, {}, {"text": ["text"]}, {**recognition_data(), "conf": []}])
def test_invalid_engine_schema_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime: Any, data: Any
) -> None:
    monkeypatch.setattr(runtime, "image_to_data", lambda *args, **kwargs: data)
    with pytest.raises(OCRError) as error:
        TesseractOCR().extract(image_file(tmp_path))
    assert error.value.code == "result"


def test_long_document_is_rejected_not_silently_truncated(tmp_path: Path, runtime: Any) -> None:
    with pytest.raises(OCRError) as error:
        TesseractOCR(max_text_chars=10).extract(image_file(tmp_path))
    assert error.value.code == "text_size"


def test_check_ready_requires_both_languages_and_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda name: "/mock/tesseract")
    calls: list[dict[str, Any]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command == ["/mock/tesseract", "--list-langs"]
        assert kwargs["timeout"] == 20
        calls.append(kwargs)
        return subprocess.CompletedProcess(command, 0, "List of available languages:\neng\nrus\n")

    monkeypatch.setattr(ocr.subprocess, "run", run)
    engine = TesseractOCR()
    engine.check_ready()
    engine.check_ready()
    assert len(calls) == 1


@pytest.mark.parametrize("scenario", ["binary", "language", "timeout", "exit"])
def test_check_ready_reports_actionable_configuration_error(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda name: None if scenario == "binary" else "/mock")

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if scenario == "timeout":
            raise subprocess.TimeoutExpired(command, 20)
        return subprocess.CompletedProcess(command, 1 if scenario == "exit" else 0, "eng\n")

    monkeypatch.setattr(ocr.subprocess, "run", run)
    with pytest.raises(OCRError) as error:
        TesseractOCR().check_ready()
    assert error.value.code in {"languages", "unavailable"}
    assert "/mock" not in str(error.value)


def test_missing_python_dependency_has_safe_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(name: str) -> None:
        raise ImportError("internal path")

    monkeypatch.setattr(ocr.importlib, "import_module", fail)
    with pytest.raises(OCRError) as error:
        TesseractOCR().check_ready()
    assert error.value.code == "unavailable"
    assert "internal path" not in str(error.value)


@pytest.mark.parametrize(
    "options",
    [
        {"max_bytes": 0},
        {"max_pixels": -1},
        {"max_text_chars": 0},
        {"timeout_seconds": 0},
        {"timeout_seconds": float("inf")},
        {"min_confidence": -1},
        {"min_confidence": 101},
    ],
)
def test_invalid_configuration_rejected(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TesseractOCR(**options)


def test_legacy_text_helper_uses_same_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        TesseractOCR, "extract", lambda self, path: OCRResult("Текст документа", 90)
    )
    assert ocr.extract_text(tmp_path / "image") == "Текст документа"
