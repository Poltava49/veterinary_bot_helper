"""Real aiogram routing with an in-memory Telegram session; no API traffic."""

import asyncio
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, GetFile, SendMessage, SetMyCommands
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

    async def close(self) -> None:
        pass

    async def make_request(self, bot: Bot, method: Any, timeout: Any = None) -> Any:
        if isinstance(method, SendMessage):
            self.sent.append(method)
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
        if isinstance(method, AnswerCallbackQuery | SetMyCommands):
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


def test_commands_buttons_text_and_duplicate_updates() -> None:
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
                    "Помощь",
                    "Новый диалог",
                    "Задать вопрос",
                    "Загрузить документ",
                    "/unknown",
                    "У кошки вопрос",
                ],
                1,
            ):
                await dispatcher.feed_update(bot, update(number, text=value))
            assert len(session.sent) == 11
            assert "Демо режим" in session.sent[0].text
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
            token = keyboard.inline_keyboard[0][0].callback_data.removeprefix("ocr:")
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

    asyncio.run(scenario())
