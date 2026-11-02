"""Pinned downloads, honest streaming metrics and explicit optional MLX execution."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from veterinary_helper.training import smoke

MLX_SHA = "a" * 40
SOURCE_SHA = "b" * 40


@pytest.fixture
def project(tmp_path: Path) -> Path:
    config = tmp_path / "configs"
    config.mkdir()
    (config / "system_prompt.txt").write_text("Отвечай по-русски.", encoding="utf-8")
    (config / "training.yaml").write_text(
        json.dumps(
            {
                "model": {
                    "mlx_id": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                    "mlx_revision": MLX_SHA,
                    "source_id": "Qwen/Qwen3-4B-Instruct-2507",
                    "source_revision": SOURCE_SHA,
                    "local_path": "artifacts/models/qwen3",
                }
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def change_model_config(project: Path, **changes: object) -> None:
    path = project / "configs/training.yaml"
    config = json.loads(path.read_text())
    config["model"].update(changes)
    path.write_text(json.dumps(config), encoding="utf-8")


def response(text: str, tokens: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        prompt_tokens=30,
        prompt_tps=150.0,
        generation_tokens=tokens,
        generation_tps=25.0,
        finish_reason="stop",
    )


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """No optional runtime is imported and no model or network is used."""
    runtime = SimpleNamespace(
        metal=SimpleNamespace(is_available=Mock(return_value=True)),
        random=SimpleNamespace(seed=Mock()),
        reset_peak_memory=Mock(),
        synchronize=Mock(),
        get_peak_memory=Mock(return_value=2_500_000_000),
    )
    tokenizer = SimpleNamespace(apply_chat_template=Mock(return_value="formatted prompt"))
    model = object()
    mlx_lm = SimpleNamespace(
        load=Mock(return_value=(model, tokenizer)),
        stream_generate=Mock(side_effect=lambda *args, **kwargs: iter([response("Ответ.")])),
    )
    sampler = object()
    sample_utils = SimpleNamespace(make_sampler=Mock(return_value=sampler))

    def snapshot_download(**kwargs: object) -> str:
        destination = Path(str(kwargs["local_dir"]))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "quantization": {"bits": 4}}),
            encoding="utf-8",
        )
        return str(destination)

    hub = SimpleNamespace(snapshot_download=Mock(side_effect=snapshot_download))
    process = SimpleNamespace(memory_info=Mock(return_value=SimpleNamespace(rss=3_000_000_000)))
    psutil = SimpleNamespace(
        Process=Mock(return_value=process),
        swap_memory=Mock(return_value=SimpleNamespace(used=1234)),
        virtual_memory=Mock(return_value=SimpleNamespace(total=16 * 1024**3)),
    )
    modules = {
        "mlx.core": runtime,
        "mlx_lm": mlx_lm,
        "mlx_lm.sample_utils": sample_utils,
        "huggingface_hub": hub,
        "psutil": psutil,
    }
    original_import = smoke.importlib.import_module

    def import_module(name: str, package: str | None = None) -> object:
        if name in modules:
            return modules[name]
        return original_import(name, package)

    monkeypatch.setattr(smoke.importlib, "import_module", import_module)
    monkeypatch.setattr(smoke.importlib.metadata, "version", lambda name: "test-version")
    monkeypatch.setattr(smoke.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(smoke.platform, "machine", lambda: "arm64")
    return SimpleNamespace(
        runtime=runtime,
        tokenizer=tokenizer,
        model=model,
        mlx_lm=mlx_lm,
        sampler=sampler,
        sample_utils=sample_utils,
        hub=hub,
    )


def test_pinned_config_resolves_project_local_weights(project: Path) -> None:
    config = smoke.load_config(project)

    assert config.revision == MLX_SHA
    assert config.source_reference_revision == SOURCE_SHA
    assert config.model_dir == project / "artifacts/models/qwen3"


@pytest.mark.parametrize("key", ["mlx_revision", "source_revision"])
@pytest.mark.parametrize("revision", [None, "main", "a" * 39, "A" * 40, "z" * 40])
def test_floating_or_invalid_revision_is_rejected(
    project: Path, key: str, revision: str | None
) -> None:
    change_model_config(project, **{key: revision})

    with pytest.raises(ValueError, match="pinned 40-character"):
        smoke.load_config(project)


@pytest.mark.parametrize("path", ["../outside", "/tmp/outside-vet-project"])
def test_download_cannot_escape_project(project: Path, path: str) -> None:
    change_model_config(project, local_path=path)

    with pytest.raises(ValueError, match="inside the project"):
        smoke.load_config(project)


def test_symlink_escape_is_rejected(project: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    (project / "escaped").symlink_to(outside, target_is_directory=True)
    change_model_config(project, local_path="escaped/model")

    with pytest.raises(ValueError, match="inside the project"):
        smoke.load_config(project)


def test_unexpected_model_repository_is_rejected(project: Path) -> None:
    change_model_config(project, mlx_id="other/model")

    with pytest.raises(ValueError, match="Qwen3 4-bit"):
        smoke.load_config(project)


@pytest.mark.parametrize("quantization_key", ["quantization", "quantization_config"])
def test_supported_quantization_config_fields(tmp_path: Path, quantization_key: str) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3", quantization_key: {"bits": 4}})
    )

    smoke.validate_model_config(tmp_path)


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "llama", "quantization": {"bits": 4}},
        {"model_type": "qwen3", "quantization": {"bits": 8}},
        {"model_type": "qwen3"},
    ],
)
def test_wrong_architecture_or_quantization_is_rejected(tmp_path: Path, config: dict) -> None:
    (tmp_path / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="model_type=qwen3"):
        smoke.validate_model_config(tmp_path)


def test_streaming_metrics_use_final_counters_once(fake_backend: SimpleNamespace) -> None:
    backend = fake_backend
    backend.mlx_lm.stream_generate.side_effect = lambda *args, **kwargs: iter(
        [response("", 0), response("Привет", 1), response("!", 2)]
    )
    messages = [{"role": "user", "content": "Привет"}]

    result = smoke.measure_generation(
        backend.runtime,
        backend.mlx_lm,
        backend.model,
        backend.tokenizer,
        messages,
        backend.sampler,
        32,
    )

    assert result["answer"] == "Привет!"
    assert result["generation_tokens"] == 2
    assert result["prompt_tokens"] == 30
    assert result["generation_tokens_per_second"] == 25.0
    assert result["mlx_peak_bytes"] == 2_500_000_000
    assert 0 <= result["first_text_chunk_seconds"] <= result["wall_seconds"]
    backend.runtime.reset_peak_memory.assert_called_once()
    backend.runtime.synchronize.assert_called_once()
    backend.tokenizer.apply_chat_template.assert_called_once_with(
        messages, tokenize=False, add_generation_prompt=True
    )


@pytest.mark.parametrize(
    ("chunks", "error"), [([], "no generation response"), ([response("  ")], "empty answer")]
)
def test_empty_generation_fails(fake_backend: SimpleNamespace, chunks: list, error: str) -> None:
    backend = fake_backend
    backend.mlx_lm.stream_generate.side_effect = lambda *args, **kwargs: iter(chunks)

    with pytest.raises(RuntimeError, match=error):
        smoke.measure_generation(
            backend.runtime,
            backend.mlx_lm,
            backend.model,
            backend.tokenizer,
            [],
            backend.sampler,
            32,
        )


def test_language_heuristic_handles_nonletters_and_mixed_text() -> None:
    assert smoke.language_stats("123 !")["cyrillic_fraction"] == 0.0
    stats = smoke.language_stats("Ёж cat")
    assert stats["alphabetic_characters"] == 5
    assert stats["russian_cyrillic_characters"] == 2
    assert stats["cyrillic_fraction"] == 0.4


@pytest.mark.parametrize(("system", "machine"), [("Linux", "arm64"), ("Darwin", "x86_64")])
def test_unsupported_platform_fails_before_runtime_loading(
    project: Path,
    fake_backend: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
) -> None:
    monkeypatch.setattr(smoke.platform, "system", lambda: system)
    monkeypatch.setattr(smoke.platform, "machine", lambda: machine)

    with pytest.raises(RuntimeError, match="Apple Silicon"):
        smoke.run_smoke(project)
    fake_backend.hub.snapshot_download.assert_not_called()


@pytest.mark.parametrize("max_tokens", [0, 513])
def test_token_limit_is_checked_before_download(
    project: Path, fake_backend: SimpleNamespace, max_tokens: int
) -> None:
    with pytest.raises(ValueError, match="between 1 and 512"):
        smoke.run_smoke(project, max_tokens=max_tokens)
    fake_backend.hub.snapshot_download.assert_not_called()


def test_missing_metal_fails_before_download(project: Path, fake_backend: SimpleNamespace) -> None:
    fake_backend.runtime.metal.is_available.return_value = False

    with pytest.raises(RuntimeError, match="Metal is not available"):
        smoke.run_smoke(project)
    fake_backend.hub.snapshot_download.assert_not_called()


def test_smoke_downloads_pinned_weights_and_writes_reproducible_manifest(
    project: Path, fake_backend: SimpleNamespace
) -> None:
    report_path = smoke.run_smoke(project, max_tokens=64)
    report = json.loads(report_path.read_text())

    assert report_path.parent.parent == project / "artifacts/runs"
    assert report["weights"]["revision"] == MLX_SHA
    assert report["weights"]["local_path"] == "artifacts/models/qwen3"
    assert report["source_reference"]["revision"] == SOURCE_SHA
    assert "not established" in report["source_reference"]["note"]
    assert report["generation"] == {
        "seed": 42,
        "temperature": 0.0,
        "max_tokens": 64,
        "warmup_tokens": 8,
    }
    assert len(report["results"]) == len(smoke.PROMPTS)
    assert all(r["answer"] == "Ответ." for r in report["results"])
    assert report["swap_used_before_requests_bytes"] == 1234
    assert report["system_memory_total_bytes"] == 16 * 1024**3
    download = fake_backend.hub.snapshot_download.call_args.kwargs
    assert download["revision"] == MLX_SHA
    assert download["repo_id"] == "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    fake_backend.mlx_lm.load.assert_called_once_with(
        str(project / "artifacts/models/qwen3"), lazy=False, trust_remote_code=False
    )
    fake_backend.runtime.random.seed.assert_called_once_with(42)
    fake_backend.sample_utils.make_sampler.assert_called_once_with(temp=0.0)
    requests = fake_backend.mlx_lm.stream_generate.call_args_list
    assert requests[0].kwargs["max_tokens"] == 8
    assert all(call.kwargs["max_tokens"] == 64 for call in requests[1:])


def test_repeated_runs_preserve_previous_report(
    project: Path, fake_backend: SimpleNamespace
) -> None:
    first = smoke.run_smoke(project, max_tokens=32)
    original = first.read_bytes()
    second = smoke.run_smoke(project, max_tokens=32)

    assert first != second
    assert first.read_bytes() == original
    assert second.is_file()
