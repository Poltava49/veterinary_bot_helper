"""Local, manifest-checked inference; runtime imports and weight loading are explicit."""

import hashlib
import importlib
import json
import math
import platform
import re
import threading
import time
from pathlib import Path
from typing import Any, Protocol

BASE_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
BASE_REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"


class BackendError(RuntimeError):
    """Safe diagnostic: never includes the prompt, credentials or raw runtime exception."""

    def __init__(self, message: str, *, code: str = "unavailable") -> None:
        super().__init__(message)
        # Codes, unlike exception text, may be used in static UI messages and logs.
        self.code = (
            code
            if code in {"context_limit", "generation_timeout", "token_limit", "incomplete_response"}
            else "unavailable"
        )


class TextGenerator(Protocol):
    """Контракт backend, который использует общий pipeline."""

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Сгенерировать ответ по сообщениям в штатном chat template модели."""
        ...


class DemoGenerator:
    """Exercise the interface without inventing a veterinary model response."""

    def generate(self, messages: list[dict[str, str]]) -> str:
        return (
            "Демонстрационный режим: сообщение принято. Ветеринарная модель ещё не подключена. "
            "Сейчас можно проверить диалог, загрузку документов "
            "и подтверждение распознанного текста."
        )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise BackendError("Не удалось прочитать manifest или конфигурацию модели.") from None
    if not isinstance(data, dict):
        raise BackendError("Конфигурация модели должна быть JSON-объектом.")
    return data


def _verify_files(directory: Path, files: object, required: set[str]) -> None:
    if not isinstance(files, dict) or not required.issubset(files):
        raise BackendError("В manifest отсутствуют обязательные контрольные суммы.")
    for name, expected in files.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not isinstance(expected, str)
            or not re.fullmatch(r"[a-f0-9]{64}", expected)
        ):
            raise BackendError("Некорректная запись файла в manifest.")
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
            raise BackendError("Файл модели отсутствует или расположен вне каталога модели.")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise BackendError("Контрольная сумма модели или адаптера не совпадает с manifest.")
    # MLX/Transformers can consume these files implicitly. Reject unchecked alternatives.
    for path in directory.iterdir():
        if (
            path.is_file()
            and path.suffix in {".json", ".safetensors", ".jinja", ".model", ".txt"}
            and path.name != "manifest.json"
            and path.name not in files
        ):
            raise BackendError("В каталоге есть файл модели, не указанный в manifest.")


def _validate_adapter_config(config: dict[str, Any]) -> None:
    """Reject incomplete or unsupported LoRA configuration before loading weights."""
    if config.get("fine_tune_type") != "lora":
        raise BackendError("Поддерживаются только LoRA-адаптеры.")
    layers = config.get("num_layers")
    if type(layers) is not int or not 1 <= layers <= 36:
        raise BackendError("Число LoRA-слоёв должно быть целым числом от 1 до 36.")
    parameters = config.get("lora_parameters")
    if not isinstance(parameters, dict):
        raise BackendError("В конфигурации отсутствуют параметры LoRA.")
    rank = parameters.get("rank")
    if type(rank) is not int or not 1 <= rank <= 256:
        raise BackendError("Ранг LoRA должен быть целым числом от 1 до 256.")
    for name in ("scale", "dropout"):
        value = parameters.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BackendError("Некорректные scale или dropout в параметрах LoRA.")
        try:
            valid = math.isfinite(value) and (value > 0 if name == "scale" else 0 <= value < 1)
        except OverflowError:
            valid = False
        if not valid:
            raise BackendError("Некорректные scale или dropout в параметрах LoRA.")
    keys = parameters.get("keys")
    if keys is not None and (
        not isinstance(keys, list)
        or not keys
        or any(not isinstance(key, str) or not key.strip() for key in keys)
    ):
        raise BackendError("Список LoRA-модулей должен содержать непустые имена.")


class MLXGenerator:
    """One serialized model per instance; no automatic downloads or fallback to another model."""

    def __init__(
        self,
        project_root: Path,
        *,
        manifest_path: Path | None = None,
        adapter_dir: Path | None = None,
        allow_base_model: bool = False,
        max_tokens: int = 1024,
        max_context_tokens: int = 4096,
        timeout_seconds: float = 60,
    ) -> None:
        if not 1 <= max_tokens <= 2048 or max_context_tokens < max_tokens + 128:
            raise ValueError("Некорректные ограничения токенов.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Тайм-аут должен быть положительным.")
        self.project_root = project_root.resolve()
        self.manifest_path = manifest_path or self.project_root / "configs/model_manifest.json"
        self.adapter_dir = adapter_dir
        self.allow_base_model = allow_base_model
        self.max_tokens = max_tokens
        self.max_context_tokens = max_context_tokens
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._runtime: Any = None
        self._mlx_lm: Any = None
        self._sampler: Any = None

    def validate_artifacts(self) -> Path:
        """Verify the local bytes and base/adapter compatibility before importing MLX."""
        manifest = _read_json(self.manifest_path)
        if (
            manifest.get("schema_version") != 1
            or manifest.get("base_id") != BASE_ID
            or manifest.get("base_revision") != BASE_REVISION
        ):
            raise BackendError("Manifest не соответствует закреплённой Qwen3.")
        local_path = manifest.get("local_path")
        if not isinstance(local_path, str) or not local_path:
            raise BackendError("В manifest не задан локальный каталог модели.")
        model_dir = (self.project_root / local_path).resolve()
        if not model_dir.is_relative_to(self.project_root):
            raise BackendError("Каталог модели должен находиться внутри проекта.")
        _verify_files(model_dir, manifest.get("files"), {"config.json", "tokenizer_config.json"})
        if not any(name.endswith(".safetensors") for name in manifest["files"]):
            raise BackendError("В manifest отсутствуют веса модели.")
        config = _read_json(model_dir / "config.json")
        quantization = config.get("quantization")
        if (
            config.get("model_type") != "qwen3"
            or not isinstance(quantization, dict)
            or quantization.get("bits") != 4
        ):
            raise BackendError("Ожидалась Qwen3 с 4-битными весами.")
        if self.adapter_dir is None:
            if not self.allow_base_model:
                raise BackendError(
                    "LoRA-адаптер не задан. Для технической проверки исходной модели "
                    "явно задайте VET_ALLOW_BASE_MODEL=true."
                )
        else:
            adapter = _read_json(self.adapter_dir / "manifest.json")
            if any(adapter.get(key) != manifest[key] for key in ("base_id", "base_revision")):
                raise BackendError("LoRA-адаптер предназначен для другой версии базы.")
            if adapter.get("schema_version") != 1:
                raise BackendError("Неизвестная версия manifest адаптера.")
            _verify_files(
                self.adapter_dir,
                adapter.get("files"),
                {"adapter_config.json", "adapters.safetensors"},
            )
            _validate_adapter_config(_read_json(self.adapter_dir / "adapter_config.json"))
        return model_dir

    def _verify_adapter_tensors(self, model: Any, runtime: Any) -> None:
        """MLX permits partial adapter loads; this application requires every LoRA tensor."""
        if self.adapter_dir is None:
            return
        tree_utils = importlib.import_module("mlx.utils")
        expected = {
            name: tensor
            for name, tensor in tree_utils.tree_flatten(model.parameters())
            if name.rsplit(".", 1)[-1] in {"lora_a", "lora_b"}
        }
        weights = runtime.load(str(self.adapter_dir / "adapters.safetensors"))
        if not expected or not isinstance(weights, dict) or set(weights) != set(expected):
            raise BackendError("LoRA-адаптер содержит неполный или лишний набор тензоров.")
        for name, tensor in expected.items():
            counterpart = name[:-1] + ("b" if name.endswith("a") else "a")
            if counterpart not in expected or tuple(weights[name].shape) != tuple(tensor.shape):
                raise BackendError("Формы или пары тензоров LoRA не соответствуют модели.")

    def _load(self) -> None:
        if self._model is not None:
            return
        model_dir = self.validate_artifacts()
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise BackendError("MLX backend требует Mac с Apple Silicon.")
        try:
            runtime = importlib.import_module("mlx.core")
            if not runtime.metal.is_available():
                raise BackendError("Metal недоступен.")
            mlx_lm = importlib.import_module("mlx_lm")
            sample_utils = importlib.import_module("mlx_lm.sample_utils")
            model, tokenizer = mlx_lm.load(
                str(model_dir),
                adapter_path=str(self.adapter_dir) if self.adapter_dir else None,
                lazy=False,
                trust_remote_code=False,
                tokenizer_config={"trust_remote_code": False, "local_files_only": True},
            )
            self._verify_adapter_tensors(model, runtime)
            runtime.synchronize()
            self._sampler = sample_utils.make_sampler(temp=0.0)
        except BackendError:
            raise
        except Exception:
            raise BackendError(
                "Не удалось загрузить MLX-модель. Проверьте окружение и артефакты."
            ) from None
        self._runtime, self._mlx_lm = runtime, mlx_lm
        self._model, self._tokenizer = model, tokenizer

    def load(self) -> None:
        """Explicit readiness check. The application normally loads in its single worker."""
        with self._lock:
            self._load()

    def generate(self, messages: list[dict[str, str]]) -> str:
        with self._lock:
            self._load()
            try:
                prompt = self._tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True
                )
                if len(prompt) + self.max_tokens > self.max_context_tokens:
                    raise BackendError(
                        "Контекст слишком длинный. Начните новый диалог или сократите текст.",
                        code="context_limit",
                    )
                started = time.monotonic()
                parts: list[str] = []
                finish_reason = None
                stream = self._mlx_lm.stream_generate(
                    self._model,
                    self._tokenizer,
                    prompt=prompt,
                    max_tokens=self.max_tokens,
                    sampler=self._sampler,
                )
                try:
                    for chunk in stream:
                        if time.monotonic() - started > self.timeout_seconds:
                            raise BackendError(
                                "Превышено время генерации ответа.", code="generation_timeout"
                            )
                        parts.append(chunk.text)
                        finish_reason = chunk.finish_reason
                finally:
                    stream.close()
                    self._runtime.synchronize()
                result = "".join(parts).strip()
                if finish_reason == "length":
                    raise BackendError(
                        "Модель не завершила ответ. Сократите вопрос и повторите.",
                        code="token_limit",
                    )
                if not result or finish_reason != "stop":
                    raise BackendError(
                        "Модель не завершила ответ. Сократите вопрос и повторите.",
                        code="incomplete_response",
                    )
                return result
            except BackendError:
                raise
            except Exception:
                raise BackendError("Локальная модель временно недоступна.") from None
