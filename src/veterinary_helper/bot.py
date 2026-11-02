"""Russian Telegram interface; aiogram is imported only when explicitly started."""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from time import monotonic
from typing import TYPE_CHECKING, Any

from veterinary_helper import diagnostics
from veterinary_helper.activity import TypingActivities
from veterinary_helper.conversation import ConversationService, ServiceReply
from veterinary_helper.telegram_diagnostics import observe_request, telegram_error_code

if TYPE_CHECKING:
    from aiogram import Dispatcher
    from aiogram.types import CallbackQuery, Message, TelegramObject
    from typing_extensions import Buffer

ASK_BUTTON = "💬 Задать вопрос"
DOCUMENT_BUTTON = "📄 Загрузить документ"
END_BUTTON = "🏁 Завершить диалог"
RESET_BUTTON = "✨ Новый диалог"
HELP_BUTTON = "❓ Помощь"
CONFIRM_BUTTON = "✅ Текст верный"

WELCOME = (
    "Здравствуйте! Я ветеринарный помощник. Помогаю разобраться в вопросах здоровья "
    "и ухода за животными и понять текст ветеринарных документов.\n\n"
    "Напишите вид и возраст животного, что вас беспокоит и как давно. "
    "Можно прислать фото документа — сначала вы проверите распознанный текст.\n\n"
    "Я не ставлю диагнозы и не назначаю лечение. Фото животных и рентгенов не анализирую. "
    "При резком ухудшении состояния обратитесь в ветеринарную клинику.\n\n"
    "Можно продолжать диалог уточнениями. Для завершения нажмите «Завершить диалог» "
    "или отправьте /end — история и документы будут очищены."
)
HELP = (
    "Напишите вопрос о животном или прикрепите фото ветеринарного документа "
    "в формате JPEG, PNG или WEBP. В подписи можно задать вопрос. "
    "После распознавания проверьте текст, особенно числа, единицы и названия препаратов.\n\n"
    "Можно продолжать диалог уточнениями. «Завершить диалог» или /end очищает историю "
    "и документы; следующий вопрос начнёт новый диалог.\n\n"
    "/start — начало работы\n/help — помощь\n/end — завершить диалог\n"
    "/reset — очистить диалог\n/cancel — отменить текущий запрос\n/privacy — обработка данных"
)
DOCUMENT_HELP = (
    "Пришлите чёткое фото одной страницы ветеринарного документа либо файл JPEG, PNG "
    "или WEBP. Добавьте вопрос в подпись. Текст нужно будет подтвердить перед разбором. "
    "Не включайте в снимок ФИО, адреса и другие ненужные персональные данные. "
    "Фото животных и рентгенов не анализируются."
)
UNSUPPORTED = (
    "Поддерживаются текст, фотографии документов и файлы JPEG, PNG или WEBP. "
    "Для PDF пришлите нужную страницу изображением. Голосовые сообщения, видео "
    "и фотографии животных пока не поддерживаются."
)


def split_message(text: str, limit: int = 4000) -> list[str]:
    """Split plain text within Telegram's UTF-16 limit, including astral emoji."""
    if limit < 2:
        raise ValueError("Message limit must be at least two UTF-16 code units")
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for character in text:
        size = 2 if ord(character) > 0xFFFF else 1
        if length + size > limit:
            chunks.append("".join(current))
            current = []
            length = 0
        current.append(character)
        length += size
    if current:
        chunks.append("".join(current))
    return chunks or ["Не удалось подготовить ответ. Попробуйте ещё раз."]


class LimitedBuffer(io.BytesIO):
    """Stop a Telegram download at the actual byte limit, regardless of metadata."""

    def __init__(self, maximum: int) -> None:
        super().__init__()
        self.maximum = maximum

    def write(self, data: Buffer, /) -> int:
        if self.tell() + memoryview(data).nbytes > self.maximum:
            raise ValueError("Image exceeds download limit")
        return super().write(data)


def build_dispatcher(
    service: ConversationService, *, allowed_user_ids: frozenset[int] | None = None
) -> Dispatcher:
    """Create testable handlers without starting polling or making API calls."""
    from aiogram import BaseMiddleware, Dispatcher, F, Router
    from aiogram.exceptions import TelegramAPIError
    from aiogram.filters import Command, CommandStart
    from aiogram.types import (
        Document,
        InlineKeyboardButton,
        InlineKeyboardMarkup,
        KeyboardButton,
        Message,
        PhotoSize,
        ReplyKeyboardMarkup,
        Update,
    )

    if allowed_user_ids is None:
        allowed_user_ids = service.allowed_user_ids or None
    dispatcher = Dispatcher()
    router = Router(name="veterinary_helper")
    activities = TypingActivities()
    dispatcher.shutdown.register(activities.close)
    keyboard = ReplyKeyboardMarkup(
        keyboard=[
            [
                KeyboardButton(text=ASK_BUTTON, style="primary"),
                KeyboardButton(text=DOCUMENT_BUTTON, style="primary"),
            ],
            [
                KeyboardButton(text=END_BUTTON, style="danger"),
                KeyboardButton(text=RESET_BUTTON, style="success"),
            ],
            [KeyboardButton(text=HELP_BUTTON)],
        ],
        resize_keyboard=True,
        input_field_placeholder="Вопрос о животном или фото документа",
    )

    class Deduplicate(BaseMiddleware):
        async def __call__(
            self,
            handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
            event: TelegramObject,
            data: dict[str, Any],
        ) -> Any:
            if isinstance(event, Update) and not service.claim_update(event.update_id):
                return None
            return await handler(event, data)

    dispatcher.update.outer_middleware(Deduplicate())

    async def send(message: Message, reply: ServiceReply) -> None:
        if reply.route == "cancelled":
            return
        chunks = split_message(reply.text)
        for index, chunk in enumerate(chunks):
            if reply.request is not None and not service.is_request_current(reply.request):
                return
            markup: ReplyKeyboardMarkup | InlineKeyboardMarkup = keyboard
            if reply.confirmation_token and index == len(chunks) - 1:
                markup = InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(
                                text=CONFIRM_BUTTON,
                                style="success",
                                callback_data=f"ocr:{reply.confirmation_token}",
                            ),
                        ]
                    ]
                )
            started = monotonic()
            try:
                await message.answer(chunk, reply_markup=markup, parse_mode=None)
            except Exception as error:
                diagnostics.record(
                    "error",
                    stage="telegram_send",
                    code=telegram_error_code(error),
                    duration_ms=(monotonic() - started) * 1000,
                )
                # No traceback, raw request, token, or medical text in logs.
                logging.getLogger(__name__).warning("telegram_send_failed")
                return
            diagnostics.record(
                "finished", stage="telegram_send", duration_ms=(monotonic() - started) * 1000
            )

    async def process(message: Message, user_id: int, operation: Awaitable[ServiceReply]) -> None:
        bot = message.bot
        if bot is None:
            await send(message, await operation)
            return
        key = (message.chat.id, user_id)

        async def chat_action() -> object:
            try:
                return await bot.send_chat_action(
                    chat_id=message.chat.id, action="typing", request_timeout=2
                )
            except TimeoutError:
                # TypingActivities observes native and wait_for timeouts once.
                raise
            except Exception as error:
                diagnostics.record(
                    "error", stage="telegram_typing", code=telegram_error_code(error)
                )
                raise

        async with activities.show(key, chat_action):
            reply = await operation
            if reply.route == "urgent":
                await activities.stop(key)
        await send(message, reply)

    async def allowed(message: Message, user_id: int | None = None) -> bool:
        if message.chat.type != "private":
            await send(
                message, ServiceReply("Для работы с документами напишите мне в личном чате.")
            )
            return False
        sender = (
            user_id
            if user_id is not None
            else (message.from_user.id if message.from_user else None)
        )
        if sender is None:
            return False
        if allowed_user_ids is not None and sender not in allowed_user_ids:
            await send(message, ServiceReply("Бот пока доступен только участникам тестирования."))
            return False
        return True

    @router.message(CommandStart())
    async def start(message: Message) -> None:
        if await allowed(message):
            await send(
                message,
                ServiceReply(
                    WELCOME + ("\n\n" + service.mode_notice if service.mode_notice else "")
                ),
            )

    @router.message(Command("help"))
    @router.message(F.text.in_({"Помощь", HELP_BUTTON}))
    async def help_message(message: Message) -> None:
        if await allowed(message):
            await send(
                message,
                ServiceReply(HELP + ("\n\n" + service.mode_notice if service.mode_notice else "")),
            )

    @router.message(Command("privacy"))
    async def privacy(message: Message) -> None:
        if await allowed(message):
            minutes = max(1, round(service.session_ttl_seconds / 60))
            await send(
                message,
                ServiceReply(
                    "История хранится в памяти этого процесса отдельно для каждого пользователя: "
                    f"до {service.max_history_turns} обменов сообщениями. Срок бездействия — "
                    f"{minutes} минут, очистка выполняется каждые 30 секунд. "
                    "/end и /reset очищают историю и распознанный текст. "
                    "При остановке бота история теряется. Временные изображения удаляются после "
                    "распознавания, в том числе при ошибках. Документы и сообщения не записываются "
                    "в технические логи и не используются для обучения.\n\n"
                    "Сообщения проходят через Telegram и могут оставаться в его истории. "
                    "Удаление в боте не удаляет их из Telegram."
                ),
            )

    @router.message(Command("reset"))
    @router.message(F.text.in_({"Новый диалог", RESET_BUTTON}))
    async def reset(message: Message) -> None:
        if await allowed(message) and message.from_user:
            reply = service.reset(message.chat.id, message.from_user.id)
            await activities.stop((message.chat.id, message.from_user.id))
            await send(message, reply)

    @router.message(Command("end"))
    @router.message(F.text.in_({"Завершить диалог", END_BUTTON}))
    async def end(message: Message) -> None:
        if await allowed(message) and message.from_user:
            reply = service.end(message.chat.id, message.from_user.id)
            await activities.stop((message.chat.id, message.from_user.id))
            await send(message, reply)

    @router.message(Command("cancel"))
    async def cancel(message: Message) -> None:
        if await allowed(message) and message.from_user:
            reply = service.cancel(message.chat.id, message.from_user.id)
            await activities.stop((message.chat.id, message.from_user.id))
            await send(message, reply)

    @router.message(F.text.in_({"Задать вопрос", ASK_BUTTON}))
    async def ask(message: Message) -> None:
        if await allowed(message) and message.from_user:
            service.cancel(message.chat.id, message.from_user.id)
            await activities.stop((message.chat.id, message.from_user.id))
            await send(
                message,
                ServiceReply(
                    "Напишите вид и возраст животного, ваш вопрос или симптомы и их длительность."
                ),
            )

    @router.message(F.text.in_({"Загрузить документ", DOCUMENT_BUTTON}))
    async def document_help(message: Message) -> None:
        if await allowed(message):
            await send(message, ServiceReply(DOCUMENT_HELP))

    @router.callback_query(F.data.startswith("ocr:"))
    async def confirm(query: CallbackQuery) -> None:
        with suppress(TelegramAPIError):
            await query.answer()
        if not isinstance(query.message, Message) or not query.data:
            return
        if not await allowed(query.message, query.from_user.id):
            return
        await process(
            query.message,
            query.from_user.id,
            service.confirm(
                query.message.chat.id, query.from_user.id, query.data.removeprefix("ocr:")
            ),
        )

    @router.message(F.photo | F.document)
    async def image(message: Message) -> None:
        if not await allowed(message) or not message.from_user or not message.bot:
            return
        if service.ocr is None:
            await send(
                message,
                ServiceReply("Распознавание документов сейчас отключено. Пришлите текст вручную."),
            )
            return
        rejected = service.availability(message.chat.id, message.from_user.id)
        if rejected:
            await send(message, rejected)
            return
        attachment: PhotoSize | Document
        if message.photo:
            attachment = message.photo[-1]
        elif message.document and message.document.mime_type in {
            "image/jpeg",
            "image/png",
            "image/webp",
        }:
            attachment = message.document
        else:
            await send(message, ServiceReply(UNSUPPORTED))
            return
        if attachment.file_size and attachment.file_size > service.max_image_bytes:
            await send(
                message, ServiceReply("Файл слишком большой. Пришлите изображение до 10 МБ.")
            )
            return
        bot, user_id = message.bot, message.from_user.id
        request = service.capture_request(message.chat.id, user_id)

        async def load_image() -> ServiceReply:
            started = monotonic()
            try:
                with LimitedBuffer(service.max_image_bytes) as destination:
                    await bot.download(attachment.file_id, destination=destination, timeout=20)
                    payload = destination.getvalue()
            except Exception as error:
                diagnostics.record(
                    "error",
                    stage="telegram_download",
                    code=telegram_error_code(error),
                    duration_ms=(monotonic() - started) * 1000,
                )
                return service.finish_request(
                    request,
                    ServiceReply(
                        "Не удалось загрузить изображение. "
                        "Проверьте размер файла и попробуйте ещё раз."
                    ),
                )
            diagnostics.record(
                "finished", stage="telegram_download", duration_ms=(monotonic() - started) * 1000
            )
            return await service.image(
                message.chat.id, user_id, payload, caption=message.caption or "", request=request
            )

        await process(message, user_id, load_image())

    @router.message(F.text)
    async def text(message: Message) -> None:
        if not await allowed(message) or not message.from_user or not message.text:
            return
        if message.text.startswith("/"):
            await send(message, ServiceReply("Неизвестная команда. Список команд: /help."))
            return
        await process(
            message,
            message.from_user.id,
            service.text(message.chat.id, message.from_user.id, message.text),
        )

    @router.message()
    async def unsupported(message: Message) -> None:
        if await allowed(message):
            await send(message, ServiceReply(UNSUPPORTED))

    dispatcher.include_router(router)
    return dispatcher


async def run_bot(
    token: str,
    service: ConversationService,
    *,
    allowed_user_ids: frozenset[int] | None = None,
) -> None:
    """Long polling with bounded update concurrency and graceful local cleanup."""
    from aiogram import Bot
    from aiogram.types import BotCommand

    # aiogram event errors can include request contents; expose only our safe codes.
    logging.getLogger("aiogram.event").disabled = True
    bot: Bot | None = None
    cleanup_task: asyncio.Task[None] | None = None

    async def cleanup() -> None:
        while True:
            await asyncio.sleep(30)
            service.prune_expired()

    try:
        bot = Bot(token=token)
        bot.session.middleware(observe_request)
        dispatcher = build_dispatcher(service, allowed_user_ids=allowed_user_ids)
        cleanup_task = asyncio.create_task(cleanup())
        await bot.set_my_commands(
            [
                BotCommand(command="start", description="Начать работу"),
                BotCommand(command="help", description="Помощь"),
                BotCommand(command="reset", description="Очистить диалог"),
                BotCommand(command="end", description="Завершить диалог"),
                BotCommand(command="cancel", description="Отменить запрос"),
                BotCommand(command="privacy", description="Обработка данных"),
            ]
        )
        # Never discard Telegram's pending updates implicitly.
        await dispatcher.start_polling(
            bot,
            allowed_updates=dispatcher.resolve_used_update_types(),
            tasks_concurrency_limit=32,
            close_bot_session=False,
        )
    finally:
        if cleanup_task is not None:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
        try:
            if bot is not None:
                await bot.session.close()
        finally:
            await service.close()


def main() -> None:
    from veterinary_helper.runtime import main as runtime_main

    runtime_main()


if __name__ == "__main__":
    main()
