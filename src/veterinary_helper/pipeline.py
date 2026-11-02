"""Bounded text/OCR pipeline, independent from Telegram and MLX runtimes."""

import logging
from dataclasses import dataclass
from time import monotonic

from veterinary_helper import diagnostics
from veterinary_helper.dialogue import (
    active_history,
    decode_history_input,
    latest_history_document,
    model_current_input,
    model_user_input,
)
from veterinary_helper.dialogue import (
    encode_history_input as encode_history_input,
)
from veterinary_helper.guardrails import UNSAFE_RESPONSE, VeterinaryGuardrails
from veterinary_helper.llm import BackendError, TextGenerator

logger = logging.getLogger(__name__)

UNAVAILABLE = (
    "Сейчас не удалось получить ответ модели. Попробуйте позже. "
    "Если состояние животного вызывает опасения, свяжитесь с ветеринарной клиникой."
)
_LENGTH_FAILURE = (
    "Ответ модели оказался слишком длинным, поэтому завершить его не удалось. "
    "Задайте один короткий вопрос. "
    "Если состояние животного вызывает опасения, свяжитесь с ветеринарной клиникой."
)

_BACKEND_FAILURES = {
    "token_limit": _LENGTH_FAILURE,
    "generation_timeout": (
        "Модель не успела завершить ответ. Попробуйте ещё раз или задайте более короткий вопрос. "
        "Если состояние животного вызывает опасения, свяжитесь с ветеринарной клиникой."
    ),
    "context_limit": (
        "Для модели накопилось слишком много текста. Начните новый диалог или сократите вопрос "
        "и документ. Если состояние животного вызывает опасения, свяжитесь с ветеринарной клиникой."
    ),
    "incomplete_response": UNAVAILABLE,
    "unavailable": UNAVAILABLE,
}


@dataclass(frozen=True)
class PipelineResult:
    """Only accepted exchanges may become conversation history."""

    text: str
    remember: bool = False
    route: str = "in_domain"


def _model_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    messages = []
    for message in history:
        content = message["content"]
        if message["role"] == "user":
            turn = decode_history_input(content)
            content = model_user_input(turn.question, turn.document)
        messages.append({"role": message["role"], "content": content})
    return messages


def bounded_history(
    history: list[dict[str, str]], *, max_chars: int, max_turns: int
) -> list[dict[str, str]]:
    """Keep the newest complete user/assistant pairs, ignoring injected roles."""
    pairs: list[list[dict[str, str]]] = []
    pending: str | None = None
    for item in history:
        role, content = item.get("role"), item.get("content", "")
        if role == "user":
            pending = content
        elif role == "assistant" and pending is not None:
            pairs.append(
                [{"role": "user", "content": pending}, {"role": "assistant", "content": content}]
            )
            pending = None
        else:
            pending = None
    selected: list[list[dict[str, str]]] = []
    size = 0
    for pair in reversed(pairs[-max_turns:] if max_turns else []):
        length = sum(len(item["content"]) for item in pair)
        if size + length > max_chars:
            break
        selected.append(pair)
        size += length
    return [item for pair in reversed(selected) for item in pair]


class ConversationPipeline:
    """Run request checks, local generation and output checks in one sync worker."""

    def __init__(
        self,
        generator: TextGenerator,
        system_prompt: str,
        *,
        guardrails: VeterinaryGuardrails | None = None,
        max_input_chars: int = 4000,
        max_document_chars: int = 12000,
        max_history_chars: int = 12000,
        max_history_turns: int = 6,
        max_response_chars: int = 12000,
    ) -> None:
        limits = (
            max_input_chars,
            max_document_chars,
            max_history_chars,
            max_history_turns,
            max_response_chars,
        )
        if not system_prompt.strip() or any(value <= 0 for value in limits):
            raise ValueError("System prompt and positive pipeline limits are required")
        self.generator = generator
        self.system_prompt = system_prompt
        self.guardrails = guardrails or VeterinaryGuardrails()
        self.max_input_chars = max_input_chars
        self.max_document_chars = max_document_chars
        self.max_history_chars = max_history_chars
        self.max_history_turns = max_history_turns
        self.max_response_chars = max_response_chars

    def preflight(
        self,
        text: str,
        *,
        history: list[dict[str, str]] | None = None,
        document: str | None = None,
    ) -> PipelineResult | None:
        """Cheap static routing usable before a queue; never loads/calls the model."""
        text = text.strip()
        document = document.strip() if document is not None else None
        if not text and not document:
            return PipelineResult(
                "Напишите вопрос или отправьте изображение документа.", route="empty"
            )
        if len(text) > self.max_input_chars:
            return PipelineResult(
                f"Сократите вопрос до {self.max_input_chars} символов.", route="too_long"
            )
        if document is not None and len(document) > self.max_document_chars:
            return PipelineResult(
                "Документ слишком длинный. Отправьте отдельный фрагмент.", route="too_long"
            )
        previous = active_history(
            bounded_history(
                history or [], max_chars=self.max_history_chars, max_turns=self.max_history_turns
            ),
            text,
            document,
        )
        try:
            decision = self.guardrails.check_request(text, history=previous, document=document)
        except Exception:
            diagnostics.record("error", stage="guardrail", code="guardrail_error")
            return PipelineResult(UNSAFE_RESPONSE, route="guardrail_error")
        if decision.response is not None:
            return PipelineResult(decision.response, route=decision.route)
        return None

    def reply(
        self,
        text: str,
        *,
        history: list[dict[str, str]] | None = None,
        document: str | None = None,
    ) -> PipelineResult:
        """Document is accepted only after the UI has obtained user confirmation."""
        text = text.strip()
        document = document.strip() if document is not None else None
        early = self.preflight(text, history=history, document=document)
        if early is not None:
            return early
        previous = active_history(
            bounded_history(
                history or [], max_chars=self.max_history_chars, max_turns=self.max_history_turns
            ),
            text,
            document,
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            *_model_history(previous),
            {"role": "user", "content": model_current_input(text, previous, document)},
        ]
        started = monotonic()
        try:
            response = self.generator.generate(messages)
        except BackendError as exc:
            # Log only allowlisted codes, never backend text, prompts or documents.
            code = exc.code if exc.code in _BACKEND_FAILURES else "unavailable"
            diagnostics.record(
                "error", stage="generation", code=code, duration_ms=(monotonic() - started) * 1000
            )
            logger.warning("Model generation failed: code=%s", code)
            return PipelineResult(_BACKEND_FAILURES[code], route="unavailable")
        except Exception:
            diagnostics.record(
                "error",
                stage="generation",
                code="unavailable",
                duration_ms=(monotonic() - started) * 1000,
            )
            # Never include backend exception text: it can contain prompts or secrets.
            logger.warning("Model generation failed: code=unavailable")
            return PipelineResult(UNAVAILABLE, route="unavailable")
        diagnostics.record(
            "finished", stage="generation", duration_ms=(monotonic() - started) * 1000
        )
        if not isinstance(response, str) or len(response) > self.max_response_chars:
            diagnostics.record("rejected", stage="guardrail", code="blocked_response")
            return PipelineResult(UNSAFE_RESPONSE, route="blocked_response")
        source = document if document is not None else latest_history_document(previous)
        try:
            accepted = self.guardrails.check_response(response, source=source)
        except Exception:
            diagnostics.record("error", stage="guardrail", code="guardrail_error")
            return PipelineResult(UNSAFE_RESPONSE, route="guardrail_error")
        if not accepted:
            diagnostics.record("rejected", stage="guardrail", code="blocked_response")
            return PipelineResult(UNSAFE_RESPONSE, route="blocked_response")
        return PipelineResult(response.strip(), remember=True, route="in_domain")
