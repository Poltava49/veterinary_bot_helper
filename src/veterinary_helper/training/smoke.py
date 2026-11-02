"""Explicit, reproducible MLX inference check; no runtime imports at package import."""

import argparse
import importlib
import importlib.metadata
import json
import platform
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROMPTS = (
    "Какие сведения о животном стоит записать перед визитом к ветеринару? Ответь кратко.",
    "Как подготовить список вопросов ветеринару о плановом уходе за кроликом? Ответь кратко.",
    "Объясни простыми словами, зачем хранить ветеринарные выписки и результаты анализов птицы.",
)


@dataclass(frozen=True)
class SmokeConfig:
    """Pinned weights and a project-local download location."""

    repo_id: str
    revision: str
    model_dir: Path
    source_id: str
    source_reference_revision: str


def load_config(project_root: Path) -> SmokeConfig:
    """Reject floating revisions and paths outside the project before downloading."""
    yaml = importlib.import_module("yaml")
    raw = yaml.safe_load((project_root / "configs/training.yaml").read_text(encoding="utf-8"))
    model = raw["model"]
    for key in ("mlx_revision", "source_revision"):
        if not isinstance(model[key], str) or not re.fullmatch(r"[0-9a-f]{40}", model[key]):
            raise ValueError(f"model.{key} must be a pinned 40-character commit SHA")
    destination = (project_root / model["local_path"]).resolve()
    if not destination.is_relative_to(project_root.resolve()):
        raise ValueError("Model download directory must be inside the project")
    if model["mlx_id"] != "mlx-community/Qwen3-4B-Instruct-2507-4bit":
        raise ValueError("This smoke check expects the configured Qwen3 4-bit model")
    return SmokeConfig(
        repo_id=model["mlx_id"],
        revision=model["mlx_revision"],
        model_dir=destination,
        source_id=model["source_id"],
        source_reference_revision=model["source_revision"],
    )


def validate_model_config(model_dir: Path) -> None:
    """Catch an accidental architecture or quantization change before model loading."""
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    quantization = config.get("quantization", config.get("quantization_config", {}))
    if config.get("model_type") != "qwen3" or quantization.get("bits") != 4:
        raise ValueError("Expected model_type=qwen3 with 4-bit quantization")


def language_stats(text: str) -> dict[str, int | float]:
    """Report a script heuristic, not a medical or linguistic quality score."""
    letters = sum(c.isalpha() for c in text)
    cyrillic = sum("а" <= c.lower() <= "я" or c.lower() == "ё" for c in text)
    return {
        "alphabetic_characters": letters,
        "russian_cyrillic_characters": cyrillic,
        "cyrillic_fraction": cyrillic / letters if letters else 0.0,
    }


def measure_generation(
    runtime: Any,
    mlx_lm: Any,
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    sampler: Any,
    max_tokens: int,
) -> dict[str, Any]:
    """Use final streaming counters once; distinguish wall time from generation TPS."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    runtime.reset_peak_memory()
    started = time.perf_counter()
    first_chunk_seconds = None
    parts = []
    last = None
    for response in mlx_lm.stream_generate(
        model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler
    ):
        if response.text and first_chunk_seconds is None:
            first_chunk_seconds = time.perf_counter() - started
        parts.append(response.text)
        last = response
    runtime.synchronize()
    if last is None:
        raise RuntimeError("MLX returned no generation response")
    text = "".join(parts)
    if not text.strip():
        raise RuntimeError("MLX generated an empty answer")
    return {
        "messages": messages,
        "answer": text,
        "wall_seconds": time.perf_counter() - started,
        "first_text_chunk_seconds": first_chunk_seconds,
        "prompt_tokens": last.prompt_tokens,
        "prompt_tokens_per_second": last.prompt_tps,
        "generation_tokens": last.generation_tokens,
        "generation_tokens_per_second": last.generation_tps,
        "finish_reason": last.finish_reason,
        "mlx_peak_bytes": runtime.get_peak_memory(),
        "language_heuristic": language_stats(text),
    }


def run_smoke(project_root: Path, *, max_tokens: int = 128) -> Path:
    """Download pinned weights and run a warmup plus three Russian prompts on Metal."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("MLX smoke requires macOS on Apple Silicon")
    if not 1 <= max_tokens <= 512:
        raise ValueError("max_tokens must be between 1 and 512")
    project_root = project_root.resolve()
    config = load_config(project_root)
    runtime = importlib.import_module("mlx.core")
    if not runtime.metal.is_available():
        raise RuntimeError("Metal is not available")
    mlx_lm = importlib.import_module("mlx_lm")
    sample_utils = importlib.import_module("mlx_lm.sample_utils")
    hub = importlib.import_module("huggingface_hub")
    psutil = importlib.import_module("psutil")
    run_id = datetime.now(UTC).strftime("mlx-smoke-%Y%m%dT%H%M%S-%fZ")
    output = project_root / "artifacts/runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    print(f"Downloading/checking pinned snapshot: {config.repo_id}@{config.revision}", flush=True)
    download_started = time.perf_counter()
    hub.snapshot_download(
        repo_id=config.repo_id,
        revision=config.revision,
        local_dir=str(config.model_dir),
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
    )
    download_seconds = time.perf_counter() - download_started
    validate_model_config(config.model_dir)
    print("Loading model on Metal", flush=True)
    load_started = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(config.model_dir), lazy=False, trust_remote_code=False)
    runtime.synchronize()
    load_seconds = time.perf_counter() - load_started
    runtime.random.seed(42)
    sampler = sample_utils.make_sampler(temp=0.0)
    system_prompt = (project_root / "configs/system_prompt.txt").read_text(encoding="utf-8")
    system_message = {"role": "system", "content": system_prompt}
    print("Warmup", flush=True)
    measure_generation(
        runtime,
        mlx_lm,
        model,
        tokenizer,
        [system_message, {"role": "user", "content": "Ответь по-русски: чем ты помогаешь?"}],
        sampler,
        8,
    )
    process = psutil.Process()
    swap_before = psutil.swap_memory().used
    results = []
    for index, prompt in enumerate(PROMPTS, start=1):
        print(f"Measured request {index}/{len(PROMPTS)}", flush=True)
        result = measure_generation(
            runtime,
            mlx_lm,
            model,
            tokenizer,
            [system_message, {"role": "user", "content": prompt}],
            sampler,
            max_tokens,
        )
        result["process_rss_after_bytes"] = process.memory_info().rss
        results.append(result)
    packages = (
        "mlx",
        "mlx-metal",
        "mlx-lm",
        "transformers",
        "tokenizers",
        "huggingface-hub",
        "datasets",
        "psutil",
    )
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "purpose": "inference environment smoke only; no training or medical evaluation",
        "platform": {
            "system": platform.system(),
            "architecture": platform.machine(),
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
        },
        "versions": {name: importlib.metadata.version(name) for name in packages},
        "weights": {
            "repo_id": config.repo_id,
            "revision": config.revision,
            "local_path": str(config.model_dir.relative_to(project_root)),
        },
        "source_reference": {
            "repo_id": config.source_id,
            "revision": config.source_reference_revision,
            "note": "Reference only; conversion provenance is not established by this SHA",
        },
        "generation": {
            "seed": 42,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "warmup_tokens": 8,
        },
        "download_or_cache_seconds": download_seconds,
        "load_seconds": load_seconds,
        "system_memory_total_bytes": psutil.virtual_memory().total,
        "swap_used_before_requests_bytes": swap_before,
        "swap_used_after_requests_bytes": psutil.swap_memory().used,
        "results": results,
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report saved: {path}", flush=True)
    return path


def main() -> None:
    """Run only on an explicit CLI invocation; there is no import-time model loading."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    run_smoke(args.project_root, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
