"""Local manifest integrity and bounded inference without MLX or network."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from veterinary_helper import llm


def create_artifacts(root: Path) -> Path:
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "quantization": {"bits": 4}})
    )
    (model / "tokenizer_config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"synthetic weights")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model.iterdir()}
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "base_id": llm.BASE_ID,
                "base_revision": llm.BASE_REVISION,
                "local_path": "model",
                "files": files,
            }
        )
    )
    return manifest


def backend(root: Path, **kwargs: Any) -> llm.MLXGenerator:
    return llm.MLXGenerator(root, manifest_path=create_artifacts(root), **kwargs)


def runtime(
    monkeypatch: pytest.MonkeyPatch,
    generator: llm.MLXGenerator,
    *,
    finish: str = "stop",
    empty: bool = False,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1, 2, 3])

    def load(*args: Any, **kwargs: Any) -> tuple[object, object]:
        calls.append(kwargs)
        return object(), tokenizer

    def stream(*args: Any, **kwargs: Any) -> Any:
        yield SimpleNamespace(text="" if empty else "Русский ответ.", finish_reason=finish)

    modules = {
        "mlx.core": SimpleNamespace(
            metal=SimpleNamespace(is_available=lambda: True), synchronize=lambda: None
        ),
        "mlx_lm": SimpleNamespace(load=load, stream_generate=stream),
        "mlx_lm.sample_utils": SimpleNamespace(make_sampler=lambda **kw: object()),
    }
    monkeypatch.setattr(llm.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(llm.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(llm.platform, "machine", lambda: "arm64")
    return calls


def test_demo_is_explicit_not_a_fabricated_medical_answer() -> None:
    result = llm.DemoGenerator().generate([{"role": "user", "content": "Кошка кашляет"}])
    assert "Демонстрационный режим" in result
    assert "ещё не подключена" in result


def test_valid_base_requires_explicit_opt_in(tmp_path: Path) -> None:
    generator = backend(tmp_path)
    with pytest.raises(llm.BackendError, match="VET_ALLOW_BASE_MODEL"):
        generator.validate_artifacts()
    generator.allow_base_model = True
    assert generator.validate_artifacts() == tmp_path / "model"


@pytest.mark.parametrize("file", ["config.json", "model.safetensors"])
def test_changed_bytes_rejected(tmp_path: Path, file: str) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    (tmp_path / "model" / file).write_bytes(b"modified")
    with pytest.raises(llm.BackendError, match="сумма"):
        generator.validate_artifacts()


def test_unchecked_file_rejected(tmp_path: Path) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    (tmp_path / "model" / "chat_template.jinja").write_text("unverified")
    with pytest.raises(llm.BackendError, match="не указанный"):
        generator.validate_artifacts()


@pytest.mark.parametrize(
    "change",
    [
        {"base_revision": "wrong"},
        {"schema_version": 2},
        {"local_path": "../other"},
        {"local_path": ""},
        {"files": {}},
        {"files": {"config.json": "bad", "tokenizer_config.json": "bad"}},
    ],
)
def test_invalid_manifest_rejected(tmp_path: Path, change: dict[str, Any]) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    manifest = json.loads(generator.manifest_path.read_text())
    manifest.update(change)
    generator.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(llm.BackendError):
        generator.validate_artifacts()


def test_adapter_must_match_base_and_bytes(tmp_path: Path) -> None:
    generator = backend(tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps(valid_adapter_config()))
    (adapter / "adapters.safetensors").write_bytes(b"adapter")
    manifest = {
        "schema_version": 1,
        "base_id": llm.BASE_ID,
        "base_revision": "wrong",
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in adapter.iterdir()},
    }
    (adapter / "manifest.json").write_text(json.dumps(manifest))
    generator.adapter_dir = adapter
    with pytest.raises(llm.BackendError, match="другой версии"):
        generator.validate_artifacts()
    manifest["base_revision"] = llm.BASE_REVISION
    (adapter / "manifest.json").write_text(json.dumps(manifest))
    assert generator.validate_artifacts() == tmp_path / "model"


def test_load_once_uses_local_template_and_disables_remote_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    calls = runtime(monkeypatch, generator)
    generator.load()
    assert generator.generate([{"role": "user", "content": "Кошка"}]) == "Русский ответ."
    generator.generate([])
    assert len(calls) == 1
    assert calls[0]["trust_remote_code"] is False
    assert calls[0]["tokenizer_config"]["local_files_only"] is True


@pytest.mark.parametrize(
    "finish,empty,code",
    [
        ("length", False, "token_limit"),
        ("stop", True, "incomplete_response"),
        ("unexpected", False, "incomplete_response"),
    ],
)
def test_incomplete_answer_is_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finish: str, empty: bool, code: str
) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    runtime(monkeypatch, generator, finish=finish, empty=empty)
    with pytest.raises(llm.BackendError, match="не завершила") as error:
        generator.generate([])
    assert error.value.code == code


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_stream_waits_for_final_metadata_and_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finish: str
) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    runtime(monkeypatch, generator)
    generator.load()
    events = []

    def stream(*args: Any, **kwargs: Any) -> Any:
        try:
            yield SimpleNamespace(text="Незавершённый ", finish_reason=None)
            yield SimpleNamespace(text="ответ.", finish_reason=finish)
        finally:
            events.append("closed")

    generator._mlx_lm.stream_generate = stream
    generator._runtime.synchronize = lambda: events.append("synchronized")
    if finish == "stop":
        assert generator.generate([]) == "Незавершённый ответ."
    else:
        with pytest.raises(llm.BackendError) as error:
            generator.generate([])
        assert error.value.code == "token_limit"
    assert events == ["closed", "synchronized"]


def test_backend_error_codes_are_allowlisted_and_keep_message_compatibility() -> None:
    error = llm.BackendError("Diagnostic", code="private document or token")
    assert error.code == "unavailable"
    assert str(error) == "Diagnostic"


def test_context_budget_rejects_before_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    runtime(monkeypatch, generator)
    generator.load()
    generator._tokenizer.apply_chat_template = lambda *a, **kw: [0] * 4096
    with pytest.raises(llm.BackendError, match="Контекст") as error:
        generator.generate([])
    assert error.value.code == "context_limit"


def test_generation_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    runtime(monkeypatch, generator)
    ticks = iter([0.0, 61.0])
    monkeypatch.setattr(llm.time, "monotonic", lambda: next(ticks))
    with pytest.raises(llm.BackendError, match="время") as error:
        generator.generate([])
    assert error.value.code == "generation_timeout"


def test_platform_error_does_not_load_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    monkeypatch.setattr(llm.platform, "system", lambda: "Linux")
    with pytest.raises(llm.BackendError, match="Apple Silicon"):
        generator.load()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": 0},
        {"max_tokens": 4096},
        {"max_context_tokens": 100},
        {"timeout_seconds": 0},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": float("inf")},
    ],
)
def test_invalid_limits(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        llm.MLXGenerator(tmp_path, **kwargs)


def valid_adapter_config() -> dict[str, Any]:
    return {
        "fine_tune_type": "lora",
        "num_layers": 8,
        "lora_parameters": {"rank": 8, "scale": 20.0, "dropout": 0.0},
    }


def write_adapter(root: Path, config: dict[str, Any]) -> Path:
    adapter = root / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    (adapter / "adapters.safetensors").write_bytes(b"synthetic adapter weights")
    (adapter / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "base_id": llm.BASE_ID,
                "base_revision": llm.BASE_REVISION,
                "files": {
                    name: hashlib.sha256((adapter / name).read_bytes()).hexdigest()
                    for name in ("adapter_config.json", "adapters.safetensors")
                },
            }
        )
    )
    return adapter


@pytest.mark.parametrize("quantization", [None, [], "4", {}, {"bits": 8}])
def test_malformed_quantization_is_safe_backend_error(tmp_path: Path, quantization: Any) -> None:
    generator = backend(tmp_path, allow_base_model=True)
    path = tmp_path / "model/config.json"
    path.write_text(json.dumps({"model_type": "qwen3", "quantization": quantization}))
    manifest = json.loads(generator.manifest_path.read_text())
    manifest["files"]["config.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
    generator.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(llm.BackendError, match="4-битными"):
        generator.validate_artifacts()


@pytest.mark.parametrize(
    "change",
    [
        {"fine_tune_type": "dora"},
        {"num_layers": 0},
        {"num_layers": 37},
        {"num_layers": True},
        {"num_layers": 1.5},
        {"lora_parameters": None},
        {"lora_parameters": {"rank": 0, "scale": 1, "dropout": 0}},
        {"lora_parameters": {"rank": 257, "scale": 1, "dropout": 0}},
        {"lora_parameters": {"rank": True, "scale": 1, "dropout": 0}},
        {"lora_parameters": {"rank": 8, "scale": float("nan"), "dropout": 0}},
        {"lora_parameters": {"rank": 8, "scale": float("inf"), "dropout": 0}},
        {"lora_parameters": {"rank": 8, "scale": 0, "dropout": 0}},
        {"lora_parameters": {"rank": 8, "scale": "1", "dropout": 0}},
        {"lora_parameters": {"rank": 8, "scale": 1, "dropout": -0.1}},
        {"lora_parameters": {"rank": 8, "scale": 1, "dropout": 1}},
        {"lora_parameters": {"rank": 8, "scale": 1, "dropout": False}},
        {"lora_parameters": {"rank": 8, "scale": 1, "dropout": 0, "keys": []}},
        {"lora_parameters": {"rank": 8, "scale": 1, "dropout": 0, "keys": [""]}},
    ],
)
def test_adapter_configuration_is_validated_before_runtime(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    generator = backend(tmp_path)
    generator.adapter_dir = write_adapter(tmp_path, {**valid_adapter_config(), **change})
    with pytest.raises(llm.BackendError):
        generator.validate_artifacts()


@pytest.mark.parametrize("case", ["complete", "empty", "missing", "extra", "shape", "no_modules"])
def test_adapter_tensor_completeness_before_model_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    generator = backend(tmp_path)
    generator.adapter_dir = write_adapter(tmp_path, valid_adapter_config())
    names = ("model.layers.28.self_attn.q_proj.lora_a", "model.layers.28.self_attn.q_proj.lora_b")
    tensor_a = SimpleNamespace(shape=(2560, 8))
    tensor_b = SimpleNamespace(shape=(8, 2560))
    expected = dict(zip(names, (tensor_a, tensor_b), strict=True))
    weights = dict(expected)
    if case == "empty":
        weights.clear()
    elif case == "missing":
        weights.pop(names[1])
    elif case == "extra":
        weights["model.layers.28.self_attn.q_proj.weight"] = tensor_a
    elif case == "shape":
        weights[names[0]] = SimpleNamespace(shape=(128, 8))
    elif case == "no_modules":
        expected.clear()
        weights.clear()
    captured_paths: list[str] = []

    def load_weights(path: str) -> dict[str, Any]:
        captured_paths.append(path)
        return weights

    model = SimpleNamespace(parameters=lambda: expected)
    modules = {
        "mlx.core": SimpleNamespace(
            metal=SimpleNamespace(is_available=lambda: True),
            synchronize=lambda: None,
            load=load_weights,
        ),
        "mlx_lm": SimpleNamespace(load=lambda *args, **kwargs: (model, object())),
        "mlx_lm.sample_utils": SimpleNamespace(make_sampler=lambda **kwargs: object()),
        "mlx.utils": SimpleNamespace(tree_flatten=lambda parameters: list(parameters.items())),
    }
    monkeypatch.setattr(llm.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(llm.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(llm.platform, "machine", lambda: "arm64")
    if case == "complete":
        generator.load()
        assert generator._model is model
    else:
        with pytest.raises(llm.BackendError, match="LoRA"):
            generator.load()
        assert generator._model is None
        assert generator._tokenizer is None
    assert captured_paths == [str(generator.adapter_dir / "adapters.safetensors")]
