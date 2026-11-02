"""Telegram diagnostics observe failures without persisting requests or exceptions."""

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramConflictError,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramUnauthorizedError,
)
from aiogram.methods import GetMe, GetUpdates, SendMessage, SetMyCommands
from aiogram.utils.backoff import Backoff
from test_bot import OCR, Pipeline, Session, update

from veterinary_helper import diagnostics
from veterinary_helper.activity import TypingActivities
from veterinary_helper.bot import build_dispatcher
from veterinary_helper.conversation import ConversationService
from veterinary_helper.telegram_diagnostics import observe_request, telegram_error_code

PRIVATE = "SECRET-token-https://api.telegram.org/private-document-chat-987654321"
TOKEN = "12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk"


def records(root: Path) -> list[dict[str, Any]]:
    path = root / "runtime/diagnostics.log"
    content = path.read_text()
    assert PRIVATE not in content and TOKEN not in content and "987654321" not in content
    assert "Traceback" not in content
    return [json.loads(line) for line in content.splitlines()]


@pytest.mark.parametrize(
    "error,code",
    [
        (TelegramNetworkError(GetMe(), PRIVATE), "network"),
        (TelegramUnauthorizedError(GetMe(), PRIVATE), "auth"),
        (TelegramForbiddenError(GetMe(), PRIVATE), "auth"),
        (TelegramConflictError(GetMe(), PRIVATE), "conflict"),
        (TelegramRetryAfter(GetMe(), PRIVATE, retry_after=9), "rate_limit"),
        (TelegramBadRequest(GetMe(), PRIVATE), "bad_request"),
        (TelegramAPIError(GetMe(), PRIVATE), "api_error"),
        (TimeoutError(PRIVATE), "timeout"),
        (RuntimeError(PRIVATE), "error"),
    ],
)
def test_failure_types_are_allowlisted(error: Exception, code: str) -> None:
    assert telegram_error_code(error) == code


@pytest.mark.parametrize(
    "method,stage",
    [
        (GetUpdates(), "telegram_polling"),
        (GetMe(), "startup"),
        (SetMyCommands(commands=[]), "startup"),
    ],
)
def test_middleware_preserves_error_and_records_only_safe_fields(
    tmp_path: Path, method: Any, stage: str
) -> None:
    error = TelegramNetworkError(method, PRIVATE)

    async def request(bot: object, actual: object) -> None:
        assert actual is method
        raise error

    with (
        diagnostics.diagnostics_session(tmp_path),
        pytest.raises(TelegramNetworkError) as caught,
    ):
        asyncio.run(observe_request(request, object(), method))
    assert caught.value is error
    event = records(tmp_path)[0]
    assert event["event"] == "error" and event["stage"] == stage and event["code"] == "network"
    assert event["duration_ms"] >= 0
    assert set(event) == {"time", "event", "stage", "code", "duration_ms"}


def test_other_requests_passthrough_without_duplicate_event(tmp_path: Path) -> None:
    expected = object()

    async def request(bot: object, method: object) -> object:
        return expected

    with diagnostics.diagnostics_session(tmp_path):
        actual = asyncio.run(
            observe_request(request, object(), SendMessage(chat_id=987654321, text=PRIVATE))
        )
    assert actual is expected
    assert records(tmp_path) == []


def test_polling_shutdown_cancel_is_not_recorded_as_failure(tmp_path: Path) -> None:
    async def request(bot: object, method: object) -> None:
        raise asyncio.CancelledError

    with diagnostics.diagnostics_session(tmp_path), pytest.raises(asyncio.CancelledError):
        asyncio.run(observe_request(request, object(), GetUpdates()))
    assert records(tmp_path) == []


def test_native_typing_wait_timeout_is_diagnosed_once(tmp_path: Path) -> None:
    async def never_returns() -> object:
        await asyncio.Event().wait()
        raise AssertionError("Unreachable")

    with diagnostics.diagnostics_session(tmp_path):
        asyncio.run(TypingActivities(request_timeout=0.01)._refresh(never_returns))
    events = records(tmp_path)
    assert [(event["stage"], event["code"]) for event in events] == [("telegram_typing", "timeout")]


def test_actual_aiogram_poll_retry_keeps_failure_in_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class PollingSession(Session):
        calls = 0

        async def make_request(self, bot: Bot, method: Any, timeout: Any = None) -> Any:
            assert isinstance(method, GetUpdates)
            self.calls += 1
            if self.calls == 1:
                raise TelegramNetworkError(method, PRIVATE)
            return [update(123, text=PRIVATE)]

    async def no_wait(self: Backoff) -> None:
        pass

    monkeypatch.setattr(Backoff, "asleep", no_wait)

    async def scenario() -> None:
        session = PollingSession()
        bot = Bot(TOKEN, session=session)
        session.middleware(observe_request)
        listener = Dispatcher._listen_updates(bot)
        try:
            result = await anext(listener)
            assert result.update_id == 123 and session.calls == 2
        finally:
            await listener.aclose()
            await session.close()

    with diagnostics.diagnostics_session(tmp_path):
        asyncio.run(scenario())
    events = records(tmp_path)
    assert [(event["event"], event["stage"], event["code"]) for event in events] == [
        ("error", "telegram_polling", "network"),
        ("finished", "telegram_polling", "ok"),
    ]


@pytest.mark.parametrize(
    "failure", ["send", "send_unexpected", "send_timeout", "download", "typing"]
)
def test_dispatcher_diagnoses_application_boundaries_without_request_data(
    tmp_path: Path, failure: str
) -> None:
    class AwaitTypingPipeline(Pipeline):
        def __init__(self) -> None:
            super().__init__()
            self.release = threading.Event()

        def reply(self, text: str, *, history: Any = None, document: str | None = None) -> Any:
            assert self.release.wait(10), "Typing handshake did not release the pipeline"
            return super().reply(text, history=history, document=document)

    class FailedSession(Session):
        def __init__(self) -> None:
            super().__init__()
            self.typing_attempted = asyncio.Event()

        async def make_request(self, bot: Bot, method: Any, timeout: Any = None) -> Any:
            from aiogram.methods import SendChatAction

            if failure == "send" and isinstance(method, SendMessage):
                raise TelegramForbiddenError(method, PRIVATE)
            if failure == "send_unexpected" and isinstance(method, SendMessage):
                raise RuntimeError(PRIVATE)
            if failure == "send_timeout" and isinstance(method, SendMessage):
                raise TimeoutError(PRIVATE)
            if failure == "typing" and isinstance(method, SendChatAction):
                self.typing_attempted.set()
                raise TelegramNetworkError(method, PRIVATE)
            return await super().make_request(bot, method, timeout)

    async def scenario() -> None:
        session = FailedSession()
        session.failed_download = failure == "download"
        pipeline = AwaitTypingPipeline() if failure == "typing" else Pipeline()
        service = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot(TOKEN, session=session)
        dispatcher = build_dispatcher(service)
        pending: asyncio.Task[Any] | None = None
        try:
            if failure == "download":
                message = update(
                    1,
                    caption=PRIVATE,
                    photo=[{"file_id": PRIVATE, "file_unique_id": "x", "width": 1, "height": 1}],
                )
            else:
                message = update(1, text=PRIVATE)
            if isinstance(pipeline, AwaitTypingPipeline):
                # The failure must actually occur before a fast answer cancels
                # typing. Thread/Event handshakes avoid scheduler assumptions.
                pending = asyncio.create_task(dispatcher.feed_update(bot, message))
                await asyncio.wait_for(session.typing_attempted.wait(), timeout=5)
                pipeline.release.set()
                await pending
            else:
                await dispatcher.feed_update(bot, message)
        finally:
            if isinstance(pipeline, AwaitTypingPipeline):
                pipeline.release.set()
            if pending is not None:
                await pending
            await service.close()
            await session.close()

    with diagnostics.diagnostics_session(tmp_path):
        asyncio.run(scenario())
    expected = {
        "send": ("telegram_send", "auth"),
        "send_unexpected": ("telegram_send", "error"),
        "send_timeout": ("telegram_send", "timeout"),
        "download": ("telegram_download", "error"),
        "typing": ("telegram_typing", "network"),
    }[failure]
    assert any(
        (event["stage"], event["code"]) == expected and event["event"] == "error"
        for event in records(tmp_path)
    )
