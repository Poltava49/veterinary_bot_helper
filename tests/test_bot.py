"""Real aiogram routing with an in-memory Telegram session; no API traffic."""

import asyncio
import threading
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, GetFile, SendChatAction, SendMessage, SetMyCommands
from aiogram.types import File, Message, Update

from veterinary_helper.bot import LimitedBuffer, build_dispatcher, split_message
from veterinary_helper.conversation import ConversationService
from veterinary_helper.ocr import OCRResult
from veterinary_helper.pipeline import PipelineResult


class Pipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def reply(
        self, text: str, *, history: Any = None, document: str | None = None
    ) -> PipelineResult:
        self.calls.append((text, document))
        return PipelineResult("Ответ <без HTML> на русском", True)


class OCR:
    def extract(self, image: Path) -> OCRResult:
        assert image.read_bytes() == b"image"
        return OCRResult("Кошка: результат 12 г/л", 90, True)


class Session(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.sent: list[SendMessage] = []
        self.downloads = 0
        self.payload = b"image"
        self.failed_download = False
        self.actions: list[SendChatAction] = []
        self.events: list[str] = []
        self.failed_action = False
        self.commands: list[str] = []

    async def close(self) -> None:
        pass

    async def make_request(self, bot: Bot, method: Any, timeout: Any = None) -> Any:
        if isinstance(method, SendChatAction):
            self.actions.append(method)
            self.events.append("typing")
            if self.failed_action:
                raise RuntimeError("SECRET-action-token-and-private-document")
            return True
        if isinstance(method, SendMessage):
            self.sent.append(method)
            self.events.append("answer")
            return Message.model_validate(
                {
                    "message_id": len(self.sent),
                    "date": int(datetime.now(UTC).timestamp()),
                    "chat": {"id": method.chat_id, "type": "private"},
                    "text": method.text,
                },
                context={"bot": bot},
            )
        if isinstance(method, GetFile):
            self.downloads += 1
            return File(file_id=method.file_id, file_unique_id="unique", file_path="document.jpg")
        if isinstance(method, SetMyCommands):
            self.commands = [command.command for command in method.commands]
            return True
        if isinstance(method, AnswerCallbackQuery):
            return True
        raise AssertionError(f"Unexpected Telegram method {type(method).__name__}")

    async def stream_content(self, url: str, **kwargs: Any) -> AsyncGenerator[bytes, None]:
        if self.failed_download:
            raise RuntimeError("SECRET-download-error")
        yield self.payload


def update(
    number: int,
    *,
    text: str | None = None,
    user_id: int = 7,
    chat_type: str = "private",
    **extra: Any,
) -> Update:
    message: dict[str, Any] = {
        "message_id": number,
        "date": int(datetime.now(UTC).timestamp()),
        "chat": {"id": 7, "type": chat_type},
        "from": {"id": user_id, "is_bot": False, "first_name": "Tester"},
        **extra,
    }
    if text is not None:
        message["text"] = text
    return Update.model_validate({"update_id": number, "message": message})


def callback(number: int, token: str, user_id: int = 7) -> Update:
    return Update.model_validate(
        {
            "update_id": number,
            "callback_query": {
                "id": str(number),
                "chat_instance": "instance",
                "data": f"ocr:{token}",
                "from": {"id": user_id, "is_bot": False, "first_name": "Tester"},
                "message": {
                    "message_id": 99,
                    "date": int(datetime.now(UTC).timestamp()),
                    "chat": {"id": 7, "type": "private"},
                    "from": {"id": 12345, "is_bot": True, "first_name": "Bot"},
                    "text": "preview",
                },
            },
        }
    )


@pytest.mark.parametrize("decorated", [False, True], ids=["legacy", "decorated"])
def test_commands_buttons_text_and_duplicate_updates(decorated: bool) -> None:
    async def scenario() -> None:
        pipeline, session = Pipeline(), Session()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0, mode_notice="Демо режим")
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            for number, value in enumerate(
                [
                    "/start",
                    "/help",
                    "/privacy",
                    "/reset",
                    "/cancel",
                    "❓ Помощь" if decorated else "Помощь",
                    "✨ Новый диалог" if decorated else "Новый диалог",
                    "💬 Задать вопрос" if decorated else "Задать вопрос",
                    "📄 Загрузить документ" if decorated else "Загрузить документ",
                    "/unknown",
                    "У кошки вопрос",
                ],
                1,
            ):
                await dispatcher.feed_update(bot, update(number, text=value))
            assert len(session.sent) == 11
            keyboard = session.sent[0].reply_markup.model_dump(exclude_none=True)
            assert [
                [(button["text"], button.get("style")) for button in row]
                for row in keyboard["keyboard"]
            ] == [
                [("💬 Задать вопрос", "primary"), ("📄 Загрузить документ", "primary")],
                [("🏁 Завершить диалог", "danger"), ("✨ Новый диалог", "success")],
                [("❓ Помощь", None)],
            ]
            assert "Демо режим" in session.sent[0].text
            assert "Завершить диалог" in session.sent[0].text
            assert "/end" in session.sent[1].text
            assert "Telegram" in session.sent[2].text
            assert "Неизвестная" in session.sent[-2].text
            assert session.sent[-1].parse_mode is None
            assert pipeline.calls == [("У кошки вопрос", None)]
            await dispatcher.feed_update(bot, update(11, text="У кошки вопрос"))
            assert len(pipeline.calls) == 1
        finally:
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


def test_photo_preview_then_confirm_caption_and_no_cross_user_confirmation() -> None:
    async def scenario() -> None:
        pipeline, session = Pipeline(), Session()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            await dispatcher.feed_update(
                bot,
                update(
                    1,
                    photo=[
                        {
                            "file_id": "small",
                            "file_unique_id": "s",
                            "width": 10,
                            "height": 10,
                        },
                        {
                            "file_id": "large",
                            "file_unique_id": "l",
                            "width": 100,
                            "height": 100,
                            "file_size": 5,
                        },
                    ],
                    caption="Объясни анализ кошки",
                ),
            )
            assert not pipeline.calls
            assert session.downloads == 1
            keyboard = session.sent[-1].reply_markup
            confirm = keyboard.inline_keyboard[0][0]
            token = confirm.callback_data.removeprefix("ocr:")
            assert confirm.model_dump(exclude_none=True) == {
                "text": "✅ Текст верный",
                "style": "success",
                "callback_data": f"ocr:{token}",
            }
            await dispatcher.feed_update(bot, callback(2, token, user_id=8))
            assert not pipeline.calls
            assert "устарел" in session.sent[-1].text
            await dispatcher.feed_update(bot, callback(3, token))
            assert pipeline.calls == [("Объясни анализ кошки", "Кошка: результат 12 г/л")]
        finally:
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "attachment",
    [
        {"document": {"file_id": "pdf", "file_unique_id": "p", "mime_type": "application/pdf"}},
        {"voice": {"file_id": "voice", "file_unique_id": "v", "duration": 3}},
    ],
)
def test_unsupported_media_never_downloaded(attachment: dict[str, Any]) -> None:
    async def scenario() -> None:
        session = Session()
        app = ConversationService(Pipeline(), OCR())
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        try:
            await build_dispatcher(app).feed_update(bot, update(1, **attachment))
            assert session.downloads == 0
            assert "Поддерживаются" in session.sent[-1].text
        finally:
            await app.close()

    asyncio.run(scenario())


def test_image_document_and_actual_download_size_limit() -> None:
    async def scenario() -> None:
        session = Session()
        app = ConversationService(Pipeline(), OCR(), max_image_bytes=5, rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        attachment = {
            "document": {"file_id": "jpg", "file_unique_id": "j", "mime_type": "image/jpeg"}
        }
        try:
            await dispatcher.feed_update(bot, update(1, **attachment))
            assert "Распознанный" in session.sent[-1].text
            session.payload = b"123456"
            await dispatcher.feed_update(bot, update(2, **attachment))
            assert "Не удалось загрузить" in session.sent[-1].text
            session.failed_download = True
            await dispatcher.feed_update(bot, update(3, **attachment))
            assert "SECRET" not in session.sent[-1].text
            oversized = {"document": {**attachment["document"], "file_size": 100}}
            previous_downloads = session.downloads
            await dispatcher.feed_update(bot, update(4, **oversized))
            assert session.downloads == previous_downloads
        finally:
            await app.close()

    asyncio.run(scenario())


def test_private_only_allowlist_and_disabled_ocr() -> None:
    async def scenario() -> None:
        pipeline, session = Pipeline(), Session()
        app = ConversationService(pipeline, None, allowed_user_ids=frozenset({7}))
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            await dispatcher.feed_update(bot, update(1, text="Кот", chat_type="group"))
            assert "личном чате" in session.sent[-1].text
            await dispatcher.feed_update(bot, update(2, text="Кот", user_id=8))
            assert "участникам тестирования" in session.sent[-1].text
            await dispatcher.feed_update(
                bot,
                update(
                    3,
                    photo=[
                        {
                            "file_id": "p",
                            "file_unique_id": "p",
                            "width": 1,
                            "height": 1,
                        }
                    ],
                ),
            )
            assert "отключено" in session.sent[-1].text
            assert session.downloads == 0
            assert not pipeline.calls
        finally:
            await app.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("text", ["a" * 9000, "🐈" * 3000, "абв🐈" * 2000])
def test_split_preserves_text_and_utf16_limit(text: str) -> None:
    chunks = split_message(text)
    assert "".join(chunks) == text
    assert all(len(chunk.encode("utf-16-le")) // 2 <= 4000 for chunk in chunks)


def test_empty_split_and_invalid_limit() -> None:
    assert split_message("")
    with pytest.raises(ValueError):
        split_message("x", 1)


def test_limited_buffer_uses_actual_bytes() -> None:
    with LimitedBuffer(3) as buffer:
        assert buffer.write(b"123") == 3
        with pytest.raises(ValueError):
            buffer.write(b"4")


def test_ask_button_exits_document_correction_flow() -> None:
    async def scenario() -> None:
        pipeline, session = Pipeline(), Session()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            await app.image(7, 7, b"image")
            await dispatcher.feed_update(bot, update(1, text="Задать вопрос"))
            await dispatcher.feed_update(bot, update(2, text="Новый вопрос про кошку"))
            assert pipeline.calls == [("Новый вопрос про кошку", None)]
        finally:
            await app.close()

    asyncio.run(scenario())


def test_invalid_token_still_closes_service() -> None:
    from aiogram.utils.token import TokenValidationError

    from veterinary_helper.bot import run_bot

    async def scenario() -> None:
        app = ConversationService(Pipeline(), OCR())
        with pytest.raises(TokenValidationError):
            await run_bot("invalid", app)
        assert app._closed

    asyncio.run(scenario())


def test_polling_registers_commands_and_closes_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import veterinary_helper.bot as module

    async def scenario() -> None:
        session = Session()
        app = ConversationService(Pipeline(), OCR())
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)

        class Dispatcher:
            def resolve_used_update_types(self) -> list[str]:
                return ["message", "callback_query"]

            async def start_polling(self, value: Bot, **kwargs: Any) -> None:
                assert value is bot
                assert kwargs["tasks_concurrency_limit"] == 32
                assert kwargs["close_bot_session"] is False
                raise RuntimeError("polling failed")

        monkeypatch.setattr("aiogram.Bot", lambda **kwargs: bot)
        monkeypatch.setattr(module, "build_dispatcher", lambda *args, **kwargs: Dispatcher())
        with pytest.raises(RuntimeError, match="polling failed"):
            await module.run_bot("unused", app)
        assert app._closed
        assert "end" in session.commands

    asyncio.run(scenario())


@pytest.fixture
def fast_typing(monkeypatch: pytest.MonkeyPatch) -> None:
    from veterinary_helper.activity import TypingActivities

    monkeypatch.setattr(
        "veterinary_helper.bot.TypingActivities",
        lambda: TypingActivities(interval=0.005, request_timeout=0.01),
    )


class BlockingPipeline(Pipeline):
    def __init__(self) -> None:
        super().__init__()
        self.started, self.release = threading.Event(), threading.Event()

    def reply(
        self, text: str, *, history: Any = None, document: str | None = None
    ) -> PipelineResult:
        self.started.set()
        assert self.release.wait(2), "Test worker was not released"
        return super().reply(text, history=history, document=document)


class BlockingOCR(OCR):
    def __init__(self) -> None:
        self.started, self.release = threading.Event(), threading.Event()

    def extract(self, image: Path) -> OCRResult:
        self.started.set()
        assert self.release.wait(2), "Test OCR worker was not released"
        return super().extract(image)


async def wait_for_actions(session: Session, minimum: int) -> None:
    async def wait() -> None:
        while len(session.actions) < minimum:
            await asyncio.sleep(0.001)

    await asyncio.wait_for(wait(), 1)


async def generation_update(app: ConversationService, kind: str) -> Update:
    if kind == "confirm":
        preview = await app.image(7, 7, b"image", caption="Объясни анализ кошки")
        assert preview.confirmation_token
        return callback(1, preview.confirmation_token)
    if kind == "image":
        return update(
            1,
            photo=[{"file_id": "p", "file_unique_id": "p", "width": 10, "height": 10}],
        )
    return update(1, text="У кошки вопрос")


@pytest.mark.parametrize("kind", ["text", "confirm", "image"])
def test_typing_precedes_reply_refreshes_and_stops(
    fast_typing: None,
    kind: str,
) -> None:
    async def scenario() -> None:
        pipeline, ocr, session = BlockingPipeline(), BlockingOCR(), Session()
        app = ConversationService(pipeline, ocr if kind == "image" else OCR(), rate_limit_seconds=0)
        worker = ocr if kind == "image" else pipeline
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            request = await generation_update(app, kind)
            task = asyncio.create_task(dispatcher.feed_update(bot, request))
            await wait_for_actions(session, 3)
            assert worker.started.is_set()
            assert not session.sent
            assert all(
                action.action == "typing" and action.chat_id == 7 for action in session.actions
            )
            worker.release.set()
            await task
            assert session.events[0] == "typing"
            assert session.events[-1] == "answer"
            count = len(session.actions)
            await asyncio.sleep(0.02)
            assert len(session.actions) == count
        finally:
            pipeline.release.set()
            ocr.release.set()
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["text", "confirm"])
@pytest.mark.parametrize("command", ["/cancel", "/reset", "Новый диалог", "Задать вопрос"])
def test_cancel_commands_stop_typing_before_worker_finishes(
    fast_typing: None,
    kind: str,
    command: str,
) -> None:
    async def scenario() -> None:
        pipeline, session = BlockingPipeline(), Session()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            request = await generation_update(app, kind)
            pending = asyncio.create_task(dispatcher.feed_update(bot, request))
            await wait_for_actions(session, 2)
            await dispatcher.feed_update(bot, update(2, text=command))
            stopped = len(session.actions)
            await asyncio.sleep(0.02)
            assert len(session.actions) == stopped
            assert not pending.done()
            pipeline.release.set()
            await pending
        finally:
            pipeline.release.set()
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


def test_busy_reply_does_not_stop_existing_typing(fast_typing: None) -> None:
    from veterinary_helper.conversation import BUSY

    async def scenario() -> None:
        pipeline, session = BlockingPipeline(), Session()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            pending = asyncio.create_task(
                dispatcher.feed_update(bot, update(1, text="У кошки вопрос"))
            )
            await wait_for_actions(session, 2)
            await dispatcher.feed_update(bot, update(2, text="У кошки ещё вопрос"))
            assert session.sent[-1].text == BUSY
            count = len(session.actions)
            await wait_for_actions(session, count + 2)
            assert not pending.done()
            pipeline.release.set()
            await pending
        finally:
            pipeline.release.set()
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


def test_urgent_reply_stops_old_typing_before_worker_finishes(fast_typing: None) -> None:
    from veterinary_helper.guardrails import URGENT
    from veterinary_helper.pipeline import ConversationPipeline

    class Generator:
        def __init__(self) -> None:
            self.started, self.release = threading.Event(), threading.Event()

        def generate(self, messages: list[dict[str, str]]) -> str:
            self.started.set()
            assert self.release.wait(2), "Test generator was not released"
            return "Обсудите состояние животного с ветеринарным врачом."

    async def scenario() -> None:
        generator, session = Generator(), Session()
        app = ConversationService(
            ConversationPipeline(generator, "Ветеринарный помощник"),
            OCR(),
            rate_limit_seconds=0,
        )
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            pending = asyncio.create_task(
                dispatcher.feed_update(bot, update(1, text="Кот, 8 лет. Зуд"))
            )
            await wait_for_actions(session, 2)
            assert generator.started.is_set()
            await dispatcher.feed_update(bot, update(2, text="Кот не может дышать"))
            assert session.sent[-1].text == URGENT
            stopped = len(session.actions)
            await asyncio.sleep(0.02)
            assert len(session.actions) == stopped
            assert not pending.done()
            generator.release.set()
            await pending
        finally:
            generator.release.set()
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


def test_typing_api_error_does_not_block_answer_or_log_secrets(
    fast_typing: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        pipeline, session = BlockingPipeline(), Session()
        session.failed_action = True
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            pending = asyncio.create_task(
                dispatcher.feed_update(bot, update(1, text="У кошки вопрос"))
            )
            await wait_for_actions(session, 1)
            await asyncio.sleep(0.02)
            assert len(session.actions) == 1
            assert not session.sent
            pipeline.release.set()
            await pending
            assert session.sent[-1].text == "Ответ <без HTML> на русском"
            assert "SECRET" not in caplog.text
            assert "private-document" not in caplog.text
        finally:
            pipeline.release.set()
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


def test_service_timeout_stops_typing_while_worker_remains_blocked(fast_typing: None) -> None:
    from veterinary_helper.conversation import TIMEOUT

    async def scenario() -> None:
        pipeline, session = BlockingPipeline(), Session()
        app = ConversationService(
            pipeline, OCR(), rate_limit_seconds=0, request_timeout_seconds=0.03
        )
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            pending = asyncio.create_task(
                dispatcher.feed_update(bot, update(1, text="У кошки вопрос"))
            )
            await wait_for_actions(session, 2)
            await asyncio.wait_for(pending, 0.5)
            assert session.sent[-1].text == TIMEOUT
            assert pipeline.started.is_set() and not pipeline.release.is_set()
            stopped = len(session.actions)
            await asyncio.sleep(0.02)
            assert len(session.actions) == stopped
        finally:
            pipeline.release.set()
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


def test_dispatcher_shutdown_stops_typing_before_worker_release(fast_typing: None) -> None:
    async def scenario() -> None:
        pipeline, session = BlockingPipeline(), Session()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            pending = asyncio.create_task(
                dispatcher.feed_update(bot, update(1, text="У кошки вопрос"))
            )
            await wait_for_actions(session, 2)
            await dispatcher.emit_shutdown(bot=bot)
            stopped = len(session.actions)
            await asyncio.sleep(0.02)
            assert len(session.actions) == stopped
            assert not pending.done()
            pipeline.release.set()
            await pending
        finally:
            pipeline.release.set()
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("command", ["/end", "Завершить диалог", "🏁 Завершить диалог"])
def test_end_dialogue_acknowledges_and_next_question_has_no_history(command: str) -> None:
    class HistoryPipeline(Pipeline):
        def __init__(self) -> None:
            super().__init__()
            self.histories: list[list[dict[str, str]]] = []

        def reply(
            self, text: str, *, history: Any = None, document: str | None = None
        ) -> PipelineResult:
            self.histories.append(list(history or []))
            return super().reply(text, history=history, document=document)

    async def scenario() -> None:
        pipeline, session = HistoryPipeline(), Session()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            await dispatcher.feed_update(bot, update(1, text="Кот, 8 лет, зуд"))
            assert session.sent[-1].text == "Ответ <без HTML> на русском"
            keyboard = session.sent[-1].reply_markup
            assert any(
                button.text == "🏁 Завершить диалог" for row in keyboard.keyboard for button in row
            )
            await dispatcher.feed_update(bot, update(2, text="Симптом сохраняется"))
            assert pipeline.histories[-1]
            await dispatcher.feed_update(bot, update(3, text=command))
            assert "Диалог завершён" in session.sent[-1].text
            assert "очищен" in session.sent[-1].text
            await dispatcher.feed_update(bot, update(4, text="Собака, 3 года, зуд"))
            assert pipeline.histories[-1] == []
            assert len(pipeline.calls) == 3
            assert len(session.sent) == 4
        finally:
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


def test_end_invalidates_document_confirmation_but_stale_button_explains_expiry() -> None:
    from veterinary_helper.conversation import EXPIRED

    async def scenario() -> None:
        pipeline, session = Pipeline(), Session()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        try:
            preview = await app.image(7, 7, b"image")
            assert preview.confirmation_token
            await dispatcher.feed_update(bot, update(1, text="/end"))
            await dispatcher.feed_update(bot, callback(2, preview.confirmation_token))
            assert len(session.sent) == 2
            assert "Диалог завершён" in session.sent[0].text
            assert session.sent[1].text == EXPIRED
            assert not pipeline.calls
        finally:
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["text", "confirm", "image"])
@pytest.mark.parametrize("fails", [False, True])
def test_end_stops_typing_and_suppresses_late_worker_results(
    fast_typing: None, kind: str, fails: bool
) -> None:
    class EndPipeline(BlockingPipeline):
        def reply(
            self, text: str, *, history: Any = None, document: str | None = None
        ) -> PipelineResult:
            result = super().reply(text, history=history, document=document)
            if fails:
                raise RuntimeError("private-model-error")
            return result

    class EndOCR(BlockingOCR):
        def extract(self, image: Path) -> OCRResult:
            result = super().extract(image)
            if fails:
                raise RuntimeError("private-ocr-error")
            return result

    async def scenario() -> None:
        pipeline, ocr, session = EndPipeline(), EndOCR(), Session()
        app = ConversationService(pipeline, ocr if kind == "image" else OCR(), rate_limit_seconds=0)
        worker = ocr if kind == "image" else pipeline
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        pending: asyncio.Task[Any] | None = None
        try:
            request = await generation_update(app, kind)
            pending = asyncio.create_task(dispatcher.feed_update(bot, request))
            await wait_for_actions(session, 2)
            assert worker.started.is_set()
            await dispatcher.feed_update(bot, update(2, text="Завершить диалог"))
            assert len(session.sent) == 1
            assert "Диалог завершён" in session.sent[0].text
            stopped = len(session.actions)
            await asyncio.sleep(0.02)
            assert len(session.actions) == stopped
            worker.release.set()
            await pending
            assert len(session.sent) == 1
            assert app._sessions[(7, 7)].history == []
            assert app._sessions[(7, 7)].pending is None
        finally:
            pipeline.release.set()
            ocr.release.set()
            if pending is not None:
                await pending
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("fails", [False, True])
def test_end_during_download_prevents_late_preview_or_download_error(
    fast_typing: None, fails: bool
) -> None:
    class DownloadSession(Session):
        def __init__(self) -> None:
            super().__init__()
            self.started, self.release = asyncio.Event(), asyncio.Event()

        async def stream_content(self, url: str, **kwargs: Any) -> AsyncGenerator[bytes, None]:
            self.started.set()
            await self.release.wait()
            if fails:
                raise RuntimeError("private-download-error")
            yield self.payload

    async def scenario() -> None:
        pipeline, session = Pipeline(), DownloadSession()
        app = ConversationService(pipeline, OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        pending: asyncio.Task[Any] | None = None
        try:
            pending = asyncio.create_task(
                dispatcher.feed_update(bot, await generation_update(app, "image"))
            )
            await asyncio.wait_for(session.started.wait(), 1)
            await wait_for_actions(session, 2)
            await dispatcher.feed_update(bot, update(2, text="/end"))
            stopped = len(session.actions)
            await asyncio.sleep(0.02)
            assert len(session.actions) == stopped
            session.release.set()
            await pending
            assert len(session.sent) == 1
            assert "Диалог завершён" in session.sent[0].text
            assert app._sessions[(7, 7)].pending is None
            assert not pipeline.calls
        finally:
            session.release.set()
            if pending is not None:
                await pending
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())


def test_end_between_answer_chunks_prevents_remaining_old_chunks() -> None:
    class LongPipeline(Pipeline):
        def reply(
            self, text: str, *, history: Any = None, document: str | None = None
        ) -> PipelineResult:
            return PipelineResult("а" * 9000, True)

    class ChunkSession(Session):
        def __init__(self) -> None:
            super().__init__()
            self.first_chunk, self.release = asyncio.Event(), asyncio.Event()

        async def make_request(self, bot: Bot, method: Any, timeout: Any = None) -> Any:
            result = await super().make_request(bot, method, timeout)
            if isinstance(method, SendMessage) and method.text == "а" * 4000:
                self.first_chunk.set()
                await self.release.wait()
            return result

    async def scenario() -> None:
        session = ChunkSession()
        app = ConversationService(LongPipeline(), OCR(), rate_limit_seconds=0)
        bot = Bot("12345:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk", session=session)
        dispatcher = build_dispatcher(app)
        pending: asyncio.Task[Any] | None = None
        try:
            pending = asyncio.create_task(
                dispatcher.feed_update(bot, update(1, text="Кот, 8 лет, зуд"))
            )
            await asyncio.wait_for(session.first_chunk.wait(), 1)
            await dispatcher.feed_update(bot, update(2, text="/end"))
            session.release.set()
            await pending
            assert len(session.sent) == 2
            assert "Диалог завершён" in session.sent[-1].text
        finally:
            session.release.set()
            if pending is not None:
                await pending
            await app.close()
            await bot.session.close()

    asyncio.run(scenario())
