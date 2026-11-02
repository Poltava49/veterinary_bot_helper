"""Explicit application startup; importing this module neither reads .env nor loads MLX."""

import argparse
import asyncio
import importlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from veterinary_helper import diagnostics
from veterinary_helper.llm import BackendError, DemoGenerator, MLXGenerator, TextGenerator
from veterinary_helper.settings import Settings

if TYPE_CHECKING:
    from veterinary_helper.conversation import ConversationService


def load_settings(project_root: Path | None) -> Settings:
    """The CLI loads only the selected project's .env; process variables take precedence."""
    root = project_root or Path(os.getenv("VET_PROJECT_ROOT") or Path.cwd())
    root = root.expanduser().resolve()
    env_file = root / ".env"
    if env_file.is_file():
        dotenv = importlib.import_module("dotenv")
        dotenv.load_dotenv(env_file, override=False)
    return Settings.from_env(root)


def create_generator(settings: Settings) -> TextGenerator:
    if settings.backend == "demo":
        return DemoGenerator()
    return MLXGenerator(
        settings.project_root,
        adapter_dir=settings.adapter_dir,
        allow_base_model=settings.allow_base_model,
        max_tokens=settings.max_tokens,
        max_context_tokens=settings.max_context_tokens,
        timeout_seconds=settings.generation_timeout_seconds,
    )


def check_readiness(settings: Settings, *, load_model: bool = False) -> dict[str, Any]:
    """Local readiness only: never makes a Telegram request or reports token values."""
    from veterinary_helper.ocr import OCRError, TesseractOCR

    report: dict[str, Any] = {
        "backend": settings.backend,
        "telegram_token_configured": bool(settings.telegram_bot_token),
        "model_ready": False,
        "model_loaded": False,
        "artifacts_valid": False,
        "model_status": "not_checked",
        "ocr_enabled": settings.ocr_enabled,
        "ocr_ready": not settings.ocr_enabled,
    }
    try:
        prompt = (settings.configs_dir / "system_prompt.txt").read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError("System prompt пуст.")
        generator = create_generator(settings)
        if isinstance(generator, MLXGenerator):
            if load_model:
                generator.load()
                report["model_loaded"] = True
                report["model_ready"] = True
                report["model_status"] = "loaded"
            else:
                generator.validate_artifacts()
                report["model_ready"] = None
                report["model_status"] = "artifacts_valid_not_loaded"
        else:
            report["model_ready"] = True
            report["model_status"] = "demo_without_model"
        report["artifacts_valid"] = True
    except (BackendError, OSError, ValueError):
        report["model_error"] = "Проверьте system prompt, manifest, веса и настройки backend."
        report["model_status"] = "error"
    if settings.ocr_enabled:
        try:
            TesseractOCR().check_ready()
            report["ocr_ready"] = True
        except OCRError as exc:
            report["ocr_error"] = str(exc)
    return report


def create_service(settings: Settings) -> "ConversationService":
    """Compose injectable components without starting polling or generating an answer."""
    from veterinary_helper.conversation import ConversationService
    from veterinary_helper.ocr import TesseractOCR
    from veterinary_helper.pipeline import ConversationPipeline

    prompt = (settings.configs_dir / "system_prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("System prompt пуст.")
    generator = create_generator(settings)
    if isinstance(generator, MLXGenerator):
        generator.validate_artifacts()
    notice = "Демонстрационный режим: ветеринарная модель ещё не подключена."
    if settings.backend == "mlx":
        notice = (
            "Технический режим: исходная Qwen без ветеринарного дообучения."
            if settings.adapter_dir is None
            else "Экспериментальный ветеринарный помощник. Ответы требуют проверки ветеринаром."
        )
    return ConversationService(
        ConversationPipeline(generator, prompt),
        TesseractOCR() if settings.ocr_enabled else None,
        request_timeout_seconds=settings.generation_timeout_seconds + 30,
        mode_notice=notice,
        allowed_user_ids=settings.allowed_user_ids,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Русскоязычный ветеринарный Telegram-помощник")
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--check", action="store_true", help="Локальная проверка без Telegram")
    parser.add_argument(
        "--load-model", action="store_true", help="Вместе с --check загрузить веса MLX"
    )
    args = parser.parse_args(argv)
    if args.load_model and not args.check:
        parser.error("--load-model используется только вместе с --check")
    # Third-party exception messages can include network URLs containing a bot token.
    for name in ("aiogram", "aiohttp", "httpx", "httpcore"):
        logger = logging.getLogger(name)
        logger.addHandler(logging.NullHandler())
        logger.propagate = False
    if args.check:
        _execute(args)
    else:
        root = args.project_root or Path(os.getenv("VET_PROJECT_ROOT") or Path.cwd())
        with diagnostics.diagnostics_session(root.expanduser().resolve()):
            _execute(args)


def _execute(args: argparse.Namespace) -> None:
    try:
        settings = load_settings(args.project_root)
        if args.check:
            report = check_readiness(settings, load_model=args.load_model)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            raise SystemExit(0 if report["artifacts_valid"] and report["ocr_ready"] else 1)
        if not settings.telegram_bot_token:
            diagnostics.record("error", stage="startup", code="configuration")
            raise SystemExit(
                "Задайте TELEGRAM_BOT_TOKEN в окружении или .env проекта. "
                "Проверка без Telegram: vet-bot --check. См. docs/TELEGRAM.md."
            )
        from veterinary_helper.bot import run_bot
        from veterinary_helper.service_runtime import instance_lock

        with instance_lock(settings.project_root):
            asyncio.run(run_bot(settings.telegram_bot_token, create_service(settings)))
    except BackendError as exc:
        diagnostics.record("error", stage="startup", code=exc.code)
        raise SystemExit(str(exc)) from None
    except ValueError as exc:
        diagnostics.record("error", stage="startup", code="configuration")
        raise SystemExit(str(exc)) from None
    except ImportError:
        diagnostics.record("error", stage="startup", code="dependency")
        raise SystemExit(
            "Проверьте зависимости и файлы конфигурации. См. docs/TELEGRAM.md."
        ) from None
    except OSError:
        diagnostics.record("error", stage="startup", code="io_error")
        raise SystemExit(
            "Проверьте зависимости и файлы конфигурации. См. docs/TELEGRAM.md."
        ) from None
    except KeyboardInterrupt:
        pass
    except Exception:
        diagnostics.record("error", stage="startup", code="error")
        raise SystemExit(
            "Бот остановлен из-за ошибки. Проверьте настройки и соединение с Telegram."
        ) from None
