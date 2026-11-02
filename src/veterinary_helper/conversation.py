"""Bounded in-memory conversations and serialized, cancellable-at-boundary work.

No Telegram or model runtime is imported here. Timed-out synchronous work keeps
its worker slot until it really finishes; its result is discarded.
"""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, TypeVar

from veterinary_helper import diagnostics
from veterinary_helper.dialogue import active_history
from veterinary_helper.ocr import OCRError, OCRResult
from veterinary_helper.pipeline import PipelineResult, encode_history_input

T = TypeVar("T")
Key = tuple[int, int]

BUSY = "Сейчас обрабатывается другой запрос. Попробуйте немного позже."
TIMEOUT = "Обработка заняла слишком много времени. Попробуйте позже или сократите запрос."
FAILED = "Не удалось обработать запрос. Попробуйте позже."
EXPIRED = "Этот запрос уже отменён или устарел. Отправьте сообщение заново."


class Pipeline(Protocol):
    def reply(
        self,
        text: str,
        *,
        history: list[dict[str, str]] | None = None,
        document: str | None = None,
    ) -> PipelineResult: ...


class OCR(Protocol):
    def extract(self, image: Path) -> OCRResult: ...


@dataclass(frozen=True)
class ServiceReply:
    text: str
    confirmation_token: str | None = None
    route: str | None = None
    request: RequestToken | None = field(default=None, repr=False)


@dataclass
class PendingDocument:
    text: str = field(repr=False)
    caption: str = field(repr=False)
    token: str


@dataclass
class Session:
    updated: float
    history: list[dict[str, str]] = field(default_factory=list, repr=False)
    pending: PendingDocument | None = field(default=None, repr=False)
    revision: int = 0
    last_request: float = float("-inf")
    busy: bool = False


@dataclass(frozen=True)
class RequestToken:
    """Process-local operation identity, including the session's generation."""

    key: Key
    session: Session = field(repr=False)
    revision: int


class WorkCancelledError(Exception):
    """A queued request was invalidated before it reached the worker."""


class QueueFullError(Exception):
    """The bounded worker queue is full."""


class ConversationService:
    """Private-chat state; all methods are called on the same asyncio loop."""

    def __init__(
        self,
        pipeline: Pipeline,
        ocr: OCR | None,
        *,
        max_history_turns: int = 6,
        max_history_chars: int = 12000,
        session_ttl_seconds: float = 1800,
        max_sessions: int = 1000,
        rate_limit_seconds: float = 2,
        request_timeout_seconds: float = 90,
        max_queue_size: int = 4,
        max_input_chars: int = 4000,
        max_document_chars: int = 12000,
        max_image_bytes: int = 10_000_000,
        mode_notice: str = "",
        allowed_user_ids: frozenset[int] = frozenset(),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            min(
                max_history_turns,
                max_history_chars,
                max_sessions,
                max_queue_size,
                max_input_chars,
                max_document_chars,
                max_image_bytes,
            )
            <= 0
            or min(session_ttl_seconds, request_timeout_seconds) <= 0
        ):
            raise ValueError("Conversation limits must be positive")
        if rate_limit_seconds < 0:
            raise ValueError("Rate limit cannot be negative")
        self.mode_notice = mode_notice
        self.allowed_user_ids = allowed_user_ids
        self.pipeline = pipeline
        self.ocr = ocr
        self.max_history_turns = max_history_turns
        self.max_history_chars = max_history_chars
        self.session_ttl_seconds = session_ttl_seconds
        self.max_sessions = max_sessions
        self.rate_limit_seconds = rate_limit_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self.max_queue_size = max_queue_size
        self.max_input_chars = max_input_chars
        self.max_document_chars = max_document_chars
        self.max_image_bytes = max_image_bytes
        self._clock = clock
        self._sessions: OrderedDict[Key, Session] = OrderedDict()
        self._updates: OrderedDict[int, float] = OrderedDict()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vet-worker")
        self._queued = 0
        self._closed = False

    def _prune(self) -> None:
        now = self._clock()
        for key, session in list(self._sessions.items()):
            if now - session.updated >= self.session_ttl_seconds:
                session.revision += 1
                del self._sessions[key]
        while self._updates:
            update_id, created = next(iter(self._updates.items()))
            if now - created < self.session_ttl_seconds:
                break
            del self._updates[update_id]

    def prune_expired(self) -> None:
        """Remove expired sessions even while no new updates arrive."""
        self._prune()

    def claim_update(self, update_id: int) -> bool:
        """Deduplicate delivered updates in bounded process-local memory."""
        self._prune()
        if update_id in self._updates:
            return False
        self._updates[update_id] = self._clock()
        while len(self._updates) > 10000:
            self._updates.popitem(last=False)
        return True

    def _session(self, key: Key) -> Session:
        self._prune()
        if key not in self._sessions:
            if len(self._sessions) >= self.max_sessions:
                _, old = self._sessions.popitem(last=False)
                old.revision += 1
            self._sessions[key] = Session(self._clock())
        session = self._sessions[key]
        session.updated = self._clock()
        self._sessions.move_to_end(key)
        return session

    def reset(self, chat_id: int, user_id: int) -> ServiceReply:
        session = self._session((chat_id, user_id))
        session.revision += 1
        session.history.clear()
        session.pending = None
        session.busy = False
        session.last_request = float("-inf")
        return ServiceReply("История и распознанные документы очищены. Начнём новый диалог.")

    def end(self, chat_id: int, user_id: int) -> ServiceReply:
        self.reset(chat_id, user_id)
        return ServiceReply(
            "Диалог завершён. История и распознанные документы очищены. "
            "Следующий вопрос начнёт новый диалог — укажите животное и что вас беспокоит.",
            route="dialogue_ended",
        )

    def cancel(self, chat_id: int, user_id: int) -> ServiceReply:
        session = self._session((chat_id, user_id))
        session.revision += 1
        session.pending = None
        session.busy = False
        return ServiceReply("Текущий запрос отменён. Можно отправить новый вопрос.")

    def availability(self, chat_id: int, user_id: int) -> ServiceReply | None:
        """Check backpressure before downloading bytes; admission happens afterwards."""
        return self._admit(self._session((chat_id, user_id)), record=False)

    def _admit(self, session: Session, *, record: bool = True) -> ServiceReply | None:
        if self._closed or session.busy or self._queued >= self.max_queue_size:
            diagnostics.record("rejected", stage="queue", code="busy", queue_depth=self._queued)
            return ServiceReply(BUSY)
        if self._clock() - session.last_request < self.rate_limit_seconds:
            diagnostics.record(
                "rejected", stage="queue", code="rate_limited", queue_depth=self._queued
            )
            return ServiceReply("Вы отправляете запросы слишком часто. Подождите пару секунд.")
        if record:
            session.last_request = self._clock()
        return None

    async def _work(
        self, session: Session, operation: Callable[[], T], *, stage: str = "pipeline"
    ) -> T:
        if self._closed or self._queued >= self.max_queue_size:
            diagnostics.record("rejected", stage="queue", code="busy", queue_depth=self._queued)
            raise QueueFullError
        revision = session.revision
        session.busy = True
        self._queued += 1
        loop = asyncio.get_running_loop()
        queued_at = time.monotonic()
        deadline = queued_at + self.request_timeout_seconds
        diagnostics.record("queued", stage="queue", queue_depth=self._queued)

        def guarded_operation() -> T:
            started_at = time.monotonic()
            wait_ms = (started_at - queued_at) * 1000
            if self._closed or session.revision != revision:
                diagnostics.record(
                    "cancelled", stage=stage, code="cancelled", queue_wait_ms=wait_ms
                )
                raise WorkCancelledError
            if started_at >= deadline:
                diagnostics.record("timeout", stage="queue", code="timeout", queue_wait_ms=wait_ms)
                raise TimeoutError
            diagnostics.record(
                "started", stage=stage, queue_wait_ms=wait_ms, queue_depth=self._queued
            )
            code = "ok"
            try:
                return operation()
            except TimeoutError:
                code = "timeout"
                raise
            except OCRError as error:
                known_codes = {
                    "unavailable",
                    "languages",
                    "size",
                    "file",
                    "format",
                    "pixels",
                    "frames",
                    "timeout",
                    "result",
                    "empty",
                    "text_size",
                    "quality",
                }
                code = error.code if error.code in known_codes else "error"
                raise
            except Exception:
                code = "error"
                raise
            finally:
                # This measures physical work, even when the async caller timed out.
                # A finished event does not mean that a reply was delivered.
                if code == "ok" and (self._closed or session.revision != revision):
                    code = "cancelled"
                diagnostics.record(
                    "finished",
                    stage=stage,
                    code=code,
                    duration_ms=(time.monotonic() - started_at) * 1000,
                    queue_wait_ms=wait_ms,
                    queue_depth=self._queued,
                )

        future = loop.run_in_executor(self._executor, guarded_operation)

        released = False

        def finished(done: asyncio.Future[T]) -> None:
            # Both this callback and the awaiting coroutine run on the event loop.
            # An already-completed Future can be awaited before its callbacks run.
            nonlocal released
            if released:
                return
            released = True
            self._queued -= 1
            if session.revision == revision:
                session.busy = False
            # Retrieve failures even after a timeout; never log user data.
            if not done.cancelled():
                done.exception()

        future.add_done_callback(finished)
        try:
            return await asyncio.wait_for(asyncio.shield(future), self.request_timeout_seconds)
        except TimeoutError:
            if not future.done():
                diagnostics.record(
                    "timeout", stage="queue", code="timeout", queue_depth=self._queued
                )
            raise
        except asyncio.CancelledError:
            diagnostics.record(
                "cancelled", stage="queue", code="cancelled", queue_depth=self._queued
            )
            raise
        finally:
            # Release completed work synchronously before admitting the next request.
            # Timed-out work retains its slot until the real Future completes.
            if future.done():
                finished(future)

    def _current(self, key: Key, session: Session, revision: int) -> bool:
        self._prune()
        return self._sessions.get(key) is session and session.revision == revision

    def capture_request(self, chat_id: int, user_id: int) -> RequestToken:
        session = self._session((chat_id, user_id))
        return RequestToken((chat_id, user_id), session, session.revision)

    def is_request_current(self, request: RequestToken) -> bool:
        return self._current(request.key, request.session, request.revision)

    def finish_request(self, request: RequestToken, reply: ServiceReply) -> ServiceReply:
        """Suppress stale successes and failures, and guard subsequent delivery."""
        if not self.is_request_current(request):
            diagnostics.record("cancelled", stage="queue", code="cancelled")
            return ServiceReply(EXPIRED, route="cancelled")
        return replace(reply, request=request)

    def _preflight(
        self, session: Session, text: str, *, document: str | None = None
    ) -> PipelineResult | None:
        check = getattr(self.pipeline, "preflight", None)
        if check is None:
            return None
        try:
            result: PipelineResult | None = check(
                text, history=[dict(item) for item in session.history], document=document
            )
            return result
        except Exception:
            diagnostics.record("error", stage="pipeline", code="error")
            return PipelineResult(FAILED, route="unavailable")

    async def text(self, chat_id: int, user_id: int, text: str) -> ServiceReply:
        key = (chat_id, user_id)
        session = self._session(key)
        text = text.strip()
        limit = self.max_document_chars if session.pending else self.max_input_chars
        if not text or len(text) > limit:
            return ServiceReply(f"Пришлите текст от 1 до {limit} символов.")
        preflight = self._preflight(session, text)
        if not self._closed and preflight is not None and preflight.route == "urgent":
            history = session.history if session.pending else active_history(session.history, text)
            if session.busy or history != session.history:
                # Urgent guidance takes precedence over an older in-flight answer,
                # including the first request whose patient is not stored yet.
                session.revision += 1
                session.history = history
                session.busy = False
            session.pending = None
            return ServiceReply(preflight.text, route=preflight.route)
        rejected = self._admit(session)
        if rejected:
            return rejected
        if session.pending:
            session.pending = PendingDocument(text, session.pending.caption, secrets.token_hex(8))
            return self._preview(session.pending, request=self.capture_request(*key))
        return await self._generate(key, session, text)

    def _preview(
        self, document: PendingDocument, *, request: RequestToken | None = None
    ) -> ServiceReply:
        return ServiceReply(
            "Распознанный текст документа:\n\n"
            + document.text
            + "\n\nПроверьте названия, числа и единицы. Нажмите «Текст верный» или "
            "отправьте исправленный текст одним сообщением. Для отмены — /cancel.",
            document.token,
            request=request,
        )

    async def image(
        self,
        chat_id: int,
        user_id: int,
        payload: bytes,
        *,
        caption: str = "",
        request: RequestToken | None = None,
    ) -> ServiceReply:
        key = (chat_id, user_id)
        if request is not None and (request.key != key or not self.is_request_current(request)):
            return ServiceReply(EXPIRED, route="cancelled")
        session = self._session(key)
        ocr = self.ocr
        if ocr is None:
            return ServiceReply(
                "Распознавание документов сейчас отключено. Пришлите текст вручную."
            )
        if not payload or len(payload) > self.max_image_bytes:
            return ServiceReply("Изображение пустое или превышает допустимый размер.")
        if len(caption) > self.max_input_chars:
            return ServiceReply("Подпись слишком длинная. Сократите вопрос к документу.")
        rejected = self._admit(session)
        if rejected:
            return rejected
        request = request or RequestToken(key, session, session.revision)
        session.pending = None

        def recognize() -> OCRResult:
            # File lifetime belongs to the worker, including after an asyncio timeout.
            with TemporaryDirectory(prefix="vet-ocr-") as directory:
                path = Path(directory) / "upload.image"
                path.write_bytes(payload)
                return ocr.extract(path)

        try:
            result = await self._work(session, recognize, stage="ocr")
        except TimeoutError:
            return self.finish_request(request, ServiceReply(TIMEOUT))
        except QueueFullError:
            return self.finish_request(request, ServiceReply(BUSY))
        except WorkCancelledError:
            return ServiceReply(EXPIRED, route="cancelled")
        except OCRError as error:
            return self.finish_request(request, ServiceReply(str(error)))
        except Exception:
            return self.finish_request(
                request,
                ServiceReply(
                    "Не удалось прочитать документ. Пришлите чёткое изображение JPEG, PNG или WEBP "
                    "с видимым текстом либо перепишите текст вручную. Фото животных и рентгенов "
                    "бот не анализирует."
                ),
            )
        if not self.is_request_current(request):
            return ServiceReply(EXPIRED, route="cancelled")
        text = result.text.strip()
        if not text or len(text) > self.max_document_chars:
            return self.finish_request(
                request,
                ServiceReply(
                    "Не удалось получить текст подходящего объёма. Пришлите более чёткий "
                    "снимок отдельной страницы или введите текст вручную."
                ),
            )
        session.pending = PendingDocument(text, caption.strip(), secrets.token_hex(8))
        return self._preview(session.pending, request=request)

    async def confirm(self, chat_id: int, user_id: int, token: str) -> ServiceReply:
        key = (chat_id, user_id)
        session = self._session(key)
        pending = session.pending
        if pending is None or not secrets.compare_digest(pending.token, token):
            return ServiceReply(EXPIRED)
        rejected = self._admit(session)
        if rejected:
            return rejected
        session.pending = None
        question = pending.caption or "Помоги понять этот ветеринарный документ."
        return await self._generate(key, session, question, document=pending.text)

    async def _generate(
        self, key: Key, session: Session, text: str, *, document: str | None = None
    ) -> ServiceReply:
        # Persist the patient boundary even if preflight returns a static clarification.
        # Otherwise the next short answer could resurrect the previous patient's facts.
        session.history = active_history(session.history, text, document)
        preflight = self._preflight(session, text, document=document)
        if preflight is not None:
            return ServiceReply(preflight.text, route=preflight.route)
        request = RequestToken(key, session, session.revision)
        history = [dict(message) for message in session.history]
        try:
            result = await self._work(
                session, lambda: self.pipeline.reply(text, history=history, document=document)
            )
        except TimeoutError:
            return self.finish_request(request, ServiceReply(TIMEOUT))
        except QueueFullError:
            return self.finish_request(request, ServiceReply(BUSY))
        except WorkCancelledError:
            return ServiceReply(EXPIRED, route="cancelled")
        except Exception:
            return self.finish_request(request, ServiceReply(FAILED))
        if not self.is_request_current(request):
            return ServiceReply(EXPIRED, route="cancelled")
        if result.remember:
            user_text = encode_history_input(text, document)
            session.history.extend(
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": result.text},
                ]
            )
            while (
                len(session.history) > 2 * self.max_history_turns
                or sum(len(message["content"]) for message in session.history)
                > self.max_history_chars
            ):
                del session.history[:2]
        return self.finish_request(request, ServiceReply(result.text, route=result.route))

    async def close(self) -> None:
        self._closed = True
        for session in self._sessions.values():
            session.revision += 1
        self._sessions.clear()
        self._updates.clear()
        # Graceful shutdown waits for the one real worker, including timed-out work.
        await asyncio.to_thread(self._executor.shutdown, wait=True, cancel_futures=True)
