"""Model telemetry keeps technical codes while dropping clinical and exception data."""

import json
from pathlib import Path
from typing import Any

import pytest

from veterinary_helper import diagnostics
from veterinary_helper.guardrails import VeterinaryGuardrails
from veterinary_helper.llm import BackendError
from veterinary_helper.pipeline import ConversationPipeline

PRIVATE = "SECRET-token-private-document-987654321"


class Generator:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def generate(self, messages: list[dict[str, str]]) -> str:
        if self.error:
            raise self.error
        return "Уточните возраст кошки и длительность симптомов."


def read_events(root: Path) -> list[dict[str, Any]]:
    content = (root / "runtime/diagnostics.log").read_text()
    assert PRIVATE not in content and "Traceback" not in content
    return [json.loads(line) for line in content.splitlines()]


@pytest.mark.parametrize(
    "code",
    [
        "token_limit",
        "generation_timeout",
        "context_limit",
        "incomplete_response",
        "unavailable",
        PRIVATE,
    ],
)
def test_generation_error_preserves_only_supported_code(tmp_path: Path, code: str) -> None:
    with diagnostics.diagnostics_session(tmp_path):
        result = ConversationPipeline(Generator(BackendError(PRIVATE, code=code)), PRIVATE).reply(
            "У кошки зуд"
        )
    assert result.route == "unavailable"
    events = read_events(tmp_path)
    assert len(events) == 1
    assert events[0]["code"] == ("unavailable" if code == PRIVATE else code)
    assert events[0]["event"] == "error" and events[0]["stage"] == "generation"
    assert events[0]["duration_ms"] >= 0


def test_unexpected_generator_failure_is_sanitized(tmp_path: Path) -> None:
    with diagnostics.diagnostics_session(tmp_path):
        ConversationPipeline(Generator(RuntimeError(PRIVATE)), PRIVATE).reply("У кошки зуд")
    assert read_events(tmp_path)[0]["code"] == "unavailable"


def test_generation_duration_measures_generator_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moments = iter([10.0, 10.25])
    monkeypatch.setattr("veterinary_helper.pipeline.monotonic", lambda: next(moments))
    with diagnostics.diagnostics_session(tmp_path):
        result = ConversationPipeline(Generator(), PRIVATE).reply("У кошки зуд")
    assert result.remember
    event = read_events(tmp_path)[0]
    assert event["stage"] == "generation" and event["event"] == "finished"
    assert event["duration_ms"] == 250


def test_urgent_static_route_has_no_fake_generation_measurement(tmp_path: Path) -> None:
    with diagnostics.diagnostics_session(tmp_path):
        result = ConversationPipeline(Generator(RuntimeError(PRIVATE)), PRIVATE).reply(
            "Кошка не дышит"
        )
    assert result.route == "urgent"
    assert read_events(tmp_path) == []


def test_guardrail_failure_has_own_stage(tmp_path: Path) -> None:
    class BrokenGuardrails(VeterinaryGuardrails):
        def check_response(self, *args: Any, **kwargs: Any) -> bool:
            raise RuntimeError(PRIVATE)

    with diagnostics.diagnostics_session(tmp_path):
        result = ConversationPipeline(Generator(), PRIVATE, guardrails=BrokenGuardrails()).reply(
            "У кошки зуд"
        )
    assert result.route == "guardrail_error"
    assert [(event["stage"], event["code"]) for event in read_events(tmp_path)] == [
        ("generation", "ok"),
        ("guardrail", "guardrail_error"),
    ]
