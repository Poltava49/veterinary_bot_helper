"""User isolation, confirmation, lifecycle and real worker backpressure."""

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from veterinary_helper.conversation import (
    BUSY,
    EXPIRED,
    FAILED,
    TIMEOUT,
    ConversationService,
)
from veterinary_helper.ocr import OCRResult
from veterinary_helper.pipeline import PipelineResult


class Pipeline:
    def __init__(self, *, remember: bool = True, fail: bool = False) -> None:
        self.calls: list[tuple[str, list[dict[str, str]], str | None]] = []
        self.remember = remember
        self.fail = fail

    def reply(
        self,
        text: str,
        *,
        history: list[dict[str, str]] | None = None,
        document: str | None = None,
    ) -> PipelineResult:
        self.calls.append((text, history or [], document))
        if self.fail:
            raise RuntimeError("SECRET-DO-NOT-EXPOSE")
        return PipelineResult("Ответ на русском", self.remember)


class OCR:
    def __init__(self, text: str = "Кошка: гемоглобин 120 г/л", *, fail: bool = False) -> None:
        self.text = text
        self.fail = fail
        self.paths: list[Path] = []

    def extract(self, path: Path) -> OCRResult:
        assert path.is_file()
        assert path.read_bytes() == b"image"
        self.paths.append(path)
        if self.fail:
            raise RuntimeError("SECRET-OCR")
        return OCRResult(self.text, 90, True)


def service(
    pipeline: Pipeline | None = None, ocr: OCR | None = None, **kwargs: Any
) -> ConversationService:
    return ConversationService(pipeline or Pipeline(), ocr or OCR(), rate_limit_seconds=0, **kwargs)


def test_history_isolated_reset_and_bounded() -> None:
    async def scenario() -> None:
        pipeline = Pipeline()
        app = service(pipeline, max_history_turns=1)
        try:
            await app.text(1, 10, "Кот")
            await app.text(1, 20, "Собака")
            assert pipeline.calls[-1][1] == []
            await app.text(2, 10, "Птица")
            assert pipeline.calls[-1][1] == []
            await app.text(1, 10, "Продолжение")
            assert (
                json.loads(pipeline.calls[-1][1][0]["content"].split("\n", 1)[1])["question"]
                == "Кот"
            )
            await app.text(1, 10, "Ещё")
            assert len(pipeline.calls[-1][1]) == 2
            assert (
                json.loads(pipeline.calls[-1][1][0]["content"].split("\n", 1)[1])["question"]
                == "Продолжение"
            )
            app.reset(1, 10)
            await app.text(1, 10, "После сброса")
            assert pipeline.calls[-1][1] == []
        finally:
            await app.close()

    asyncio.run(scenario())


def test_ocr_requires_confirmation_and_correction_replaces_token() -> None:
    async def scenario() -> None:
        pipeline, ocr = Pipeline(), OCR()
        app = service(pipeline, ocr)
        try:
            preview = await app.image(1, 1, b"image", caption="Что значит результат у кошки?")
            assert preview.confirmation_token
            assert "120 г/л" in preview.text
            assert pipeline.calls == []
            assert not ocr.paths[-1].exists()
            wrong_user = await app.confirm(1, 2, preview.confirmation_token)
            assert wrong_user.text == EXPIRED
            corrected = await app.text(1, 1, "Кошка: гемоглобин 125 г/л")
            assert corrected.confirmation_token != preview.confirmation_token
            stale = await app.confirm(1, 1, preview.confirmation_token)
            assert stale.text == EXPIRED
            assert corrected.confirmation_token
            response = await app.confirm(1, 1, corrected.confirmation_token)
            assert response.text == "Ответ на русском"
            assert pipeline.calls[0] == (
                "Что значит результат у кошки?",
                [],
                "Кошка: гемоглобин 125 г/л",
            )
            duplicate = await app.confirm(1, 1, corrected.confirmation_token)
            assert duplicate.text == EXPIRED
        finally:
            await app.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("action", ["reset", "cancel"])
def test_commands_invalidate_pending_document(action: str) -> None:
    async def scenario() -> None:
        app = service()
        try:
            preview = await app.image(1, 1, b"image")
            getattr(app, action)(1, 1)
            assert preview.confirmation_token
            assert (await app.confirm(1, 1, preview.confirmation_token)).text == EXPIRED
        finally:
            await app.close()

    asyncio.run(scenario())


def test_ttl_and_capacity_evict_context_and_deduplicate_updates() -> None:
    async def scenario() -> None:
        now = [1.0]
        pipeline = Pipeline()
        app = service(pipeline, max_sessions=1, session_ttl_seconds=10, clock=lambda: now[0])
        try:
            assert app.claim_update(1)
            assert not app.claim_update(1)
            await app.text(1, 1, "Первый")
            await app.text(2, 2, "Второй")
            await app.text(1, 1, "Первый после вытеснения")
            assert pipeline.calls[-1][1] == []
            now[0] = 12
            app.prune_expired()
            assert app.claim_update(1)
            await app.text(1, 1, "После TTL")
            assert pipeline.calls[-1][1] == []
        finally:
            await app.close()

    asyncio.run(scenario())


def test_timeout_keeps_worker_occupied_and_discards_late_result() -> None:
    class SlowPipeline(Pipeline):
        def reply(self, text: str, **kwargs: Any) -> PipelineResult:
            release.wait(2)
            return super().reply(text, **kwargs)

    async def scenario() -> None:
        app = service(SlowPipeline(), max_queue_size=1, request_timeout_seconds=0.02)
        try:
            assert (await app.text(1, 1, "Слишком долго")).text == TIMEOUT
            assert (await app.text(2, 2, "Нельзя занять второй слот")).text == BUSY
            assert (await app.text(1, 1, "Нельзя повторить")).text == BUSY
            release.set()
            for _ in range(100):
                if not app._queued:
                    break
                await asyncio.sleep(0.005)
            assert (await app.text(1, 1, "Повтор")).text == "Ответ на русском"
            assert app.pipeline.calls[-1][1] == []
        finally:
            release.set()
            await app.close()

    release = threading.Event()
    asyncio.run(scenario())


def test_reset_while_generating_discards_response_and_context() -> None:
    started, release = threading.Event(), threading.Event()

    class SlowPipeline(Pipeline):
        def reply(self, text: str, **kwargs: Any) -> PipelineResult:
            started.set()
            release.wait(2)
            return super().reply(text, **kwargs)

    async def scenario() -> None:
        app = service(SlowPipeline())
        try:
            task = asyncio.create_task(app.text(1, 1, "Кот"))
            for _ in range(100):
                if started.is_set():
                    break
                await asyncio.sleep(0.005)
            app.reset(1, 1)
            release.set()
            assert (await task).text == EXPIRED
            await app.text(1, 1, "Новый вопрос")
            assert app.pipeline.calls[-1][1] == []
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())


def test_ocr_error_cleans_file_and_never_exposes_exception() -> None:
    async def scenario() -> None:
        ocr = OCR(fail=True)
        app = service(ocr=ocr)
        try:
            reply = await app.image(1, 1, b"image")
            assert "SECRET" not in reply.text
            assert "Не удалось прочитать" in reply.text
            assert not ocr.paths[-1].exists()
        finally:
            await app.close()

    asyncio.run(scenario())


def test_failed_or_rejected_generation_is_not_remembered() -> None:
    async def scenario() -> None:
        pipeline = Pipeline(fail=True)
        app = service(pipeline)
        try:
            assert (await app.text(1, 1, "Кот")).text == FAILED
            pipeline.fail = False
            pipeline.remember = False
            await app.text(1, 1, "Отказ")
            await app.text(1, 1, "Кот")
            assert pipeline.calls[-1][1] == []
        finally:
            await app.close()

    asyncio.run(scenario())


def test_limits_and_rate_limit() -> None:
    async def scenario() -> None:
        now = [1.0]
        app = ConversationService(
            Pipeline(),
            OCR(),
            max_input_chars=4,
            max_image_bytes=5,
            rate_limit_seconds=2,
            clock=lambda: now[0],
        )
        try:
            assert "от 1 до 4" in (await app.text(1, 1, "")).text
            assert "от 1 до 4" in (await app.text(1, 1, "12345")).text
            assert "размер" in (await app.image(1, 1, b"123456")).text
            assert "длинная" in (await app.image(1, 1, b"image", caption="12345")).text
            await app.text(1, 1, "Кот")
            assert "слишком часто" in (await app.text(1, 1, "Кот")).text
            now[0] += 3
            assert (await app.text(1, 1, "Кот")).text == "Ответ на русском"
        finally:
            await app.close()
        assert (await app.text(1, 1, "Кот")).text == BUSY

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "kwargs", [{"max_queue_size": 0}, {"request_timeout_seconds": 0}, {"rate_limit_seconds": -1}]
)
def test_invalid_limits(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ConversationService(Pipeline(), OCR(), **kwargs)


def test_history_char_bound_and_empty_ocr() -> None:
    async def scenario() -> None:
        pipeline = Pipeline()
        app = service(pipeline, OCR(""), max_history_chars=3)
        try:
            await app.text(1, 1, "Кот")
            await app.text(1, 1, "Кот")
            assert pipeline.calls[-1][1] == []
            assert "подходящего объёма" in (await app.image(1, 1, b"image")).text
        finally:
            await app.close()

    asyncio.run(scenario())


def test_queued_work_is_not_executed_after_timeout() -> None:
    release, started = threading.Event(), threading.Event()

    class SlowFirst(Pipeline):
        def reply(self, text: str, **kwargs: Any) -> PipelineResult:
            if text == "first":
                started.set()
                release.wait(2)
            return super().reply(text, **kwargs)

    async def scenario() -> None:
        pipeline = SlowFirst()
        app = service(pipeline, max_queue_size=2, request_timeout_seconds=0.05)
        try:
            first = asyncio.create_task(app.text(1, 1, "first"))
            while not started.is_set():
                await asyncio.sleep(0.001)
            assert (await app.text(2, 2, "must-not-run")).text == TIMEOUT
            assert (await first).text == TIMEOUT
            release.set()
            await app.close()
            assert [call[0] for call in pipeline.calls] == ["first"]
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())


def test_reset_cancels_queued_work_before_execution() -> None:
    release, started = threading.Event(), threading.Event()

    class SlowFirst(Pipeline):
        def reply(self, text: str, **kwargs: Any) -> PipelineResult:
            if text == "first":
                started.set()
                release.wait(2)
            return super().reply(text, **kwargs)

    async def scenario() -> None:
        pipeline = SlowFirst()
        app = service(pipeline, max_queue_size=2)
        try:
            first = asyncio.create_task(app.text(1, 1, "first"))
            while not started.is_set():
                await asyncio.sleep(0.001)
            queued = asyncio.create_task(app.text(2, 2, "must-not-run"))
            await asyncio.sleep(0.01)
            app.reset(2, 2)
            release.set()
            assert (await queued).text == EXPIRED
            await first
            assert [call[0] for call in pipeline.calls] == ["first"]
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())


def test_disabled_ocr_and_safe_ocr_error() -> None:
    from veterinary_helper.ocr import OCRError

    class MissingOCR:
        def extract(self, path: Path) -> OCRResult:
            raise OCRError("unavailable", "Распознавание временно недоступно.")

    async def scenario() -> None:
        app = ConversationService(Pipeline(), None, rate_limit_seconds=0)
        try:
            assert "отключено" in (await app.image(1, 1, b"image")).text
            app.ocr = MissingOCR()
            assert (await app.image(1, 1, b"image")).text == "Распознавание временно недоступно."
        finally:
            await app.close()

    asyncio.run(scenario())


def test_urgent_preflight_bypasses_busy_worker() -> None:
    started, release = threading.Event(), threading.Event()

    class UrgentPipeline(Pipeline):
        def preflight(self, text: str, **kwargs: Any) -> PipelineResult | None:
            if text == "urgent":
                return PipelineResult("Срочно обратитесь в ветеринарную клинику.", route="urgent")
            return None

        def reply(self, text: str, **kwargs: Any) -> PipelineResult:
            started.set()
            release.wait(2)
            return super().reply(text, **kwargs)

    async def scenario() -> None:
        pipeline = UrgentPipeline()
        app = service(pipeline, max_queue_size=1)
        try:
            first = asyncio.create_task(app.text(1, 1, "Обычный вопрос"))
            while not started.is_set():
                await asyncio.sleep(0.001)
            urgent = await asyncio.wait_for(app.text(1, 1, "urgent"), timeout=0.1)
            assert "Срочно" in urgent.text
            assert not pipeline.calls
            release.set()
            await first
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())


def test_document_history_has_structured_boundaries() -> None:
    async def scenario() -> None:
        pipeline = Pipeline()
        app = service(pipeline)
        try:
            preview = await app.image(1, 1, b"image", caption="Объясни анализ кошки")
            assert preview.confirmation_token
            await app.confirm(1, 1, preview.confirmation_token)
            await app.text(1, 1, "А этот показатель?")
            content = json.loads(pipeline.calls[-1][1][0]["content"].split("\n", 1)[1])
            assert content["question"] == "Объясни анализ кошки"
            assert content["document"] == "Кошка: гемоглобин 120 г/л"
        finally:
            await app.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("fail", [False, True])
def test_completed_worker_releases_before_deferred_callbacks(
    monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """An immediate result must not rely on the Future callback scheduling order."""
    from collections.abc import Callable
    from contextvars import Context

    callbacks: list[tuple[Callable[..., None], asyncio.Future[Any]]] = []

    class DeferredCallbacksFuture(asyncio.Future[Any]):
        def add_done_callback(
            self, callback: Callable[..., None], *, context: Context | None = None
        ) -> None:
            # Deliberately hold callbacks until after both sequential requests.
            callbacks.append((callback, self))

    async def scenario() -> None:
        pipeline = Pipeline(fail=fail)
        app = service(pipeline, max_queue_size=1)
        loop = asyncio.get_running_loop()

        def complete_immediately(
            executor: Any, operation: Callable[[], Any]
        ) -> asyncio.Future[Any]:
            future = DeferredCallbacksFuture()
            try:
                future.set_result(operation())
            except Exception as error:
                future.set_exception(error)
            return future

        try:
            with monkeypatch.context() as scoped:
                scoped.setattr(loop, "run_in_executor", complete_immediately)
                for text in ("Первый вопрос", "Следующий вопрос"):
                    reply = await app.text(1, 1, text)
                    assert reply.text == (FAILED if fail else "Ответ на русском")
                    assert app._queued == 0
                    assert app._sessions[(1, 1)].busy is False
                assert len(pipeline.calls) == 2
                assert len(callbacks) == 2
                for callback, future in callbacks:
                    callback(future)
                    callback(future)  # Releasing the same completion is idempotent.
                assert app._queued == 0
                assert app._sessions[(1, 1)].busy is False
        finally:
            await app.close()

    asyncio.run(scenario())


def test_real_pipeline_keeps_patient_facts_across_short_followups() -> None:
    from veterinary_helper.pipeline import ConversationPipeline

    class Recorder:
        def __init__(self) -> None:
            self.messages: list[list[dict[str, str]]] = []

        def generate(self, messages: list[dict[str, str]]) -> str:
            self.messages.append(messages)
            return "Обратитесь в ветеринарную клинику для осмотра животного."

    async def scenario() -> None:
        generator = Recorder()
        app = ConversationService(
            ConversationPipeline(generator, "Ветеринарный помощник"),
            None,
            rate_limit_seconds=0,
        )
        turns = [
            "Кот, 8 лет. Громко кричит при мочеиспускании",
            "Частое мочеиспускание. Порода шотландская вислоухая",
            "Запах мочи резкий",
            "Уже говорил про частое мочеиспускание",
            "Рвоты нет",
        ]
        try:
            for index, turn in enumerate(turns):
                await app.text(1, 1, turn)
                assert len(generator.messages) == index + 1
            messages = generator.messages[-1]
            user_messages = [m["content"] for m in messages if m["role"] == "user"]
            assert user_messages[:-1] == turns[:-1]
            assert user_messages[-1].endswith(turns[-1])
            for fact in turns[:-1]:
                assert fact in user_messages[-1]
            assert len([m for m in messages if m["role"] == "assistant"]) == 4
            app.reset(1, 1)
            await app.text(1, 1, "Уже говорил про частое мочеиспускание")
            assert len(generator.messages) == len(turns)
        finally:
            await app.close()

    asyncio.run(scenario())


def test_static_new_patient_clarification_cannot_restore_previous_patient() -> None:
    from veterinary_helper.pipeline import ConversationPipeline

    class Recorder:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages: list[dict[str, str]]) -> str:
            self.calls += 1
            return "Обратитесь в ветеринарную клинику для осмотра животного."

    async def scenario() -> None:
        generator = Recorder()
        app = ConversationService(
            ConversationPipeline(generator, "Ветеринарный помощник"),
            None,
            rate_limit_seconds=0,
        )
        try:
            await app.text(1, 1, "Кот, 8 лет. Частое мочеиспускание")
            assert generator.calls == 1
            await app.text(1, 1, "Теперь о другом животном")
            assert app._sessions[(1, 1)].history == []
            await app.text(1, 1, "2 дня")
            assert generator.calls == 1
        finally:
            await app.close()

    asyncio.run(scenario())


def test_new_species_does_not_receive_previous_patient_or_document() -> None:
    from veterinary_helper.pipeline import ConversationPipeline

    class Recorder:
        def __init__(self) -> None:
            self.messages: list[list[dict[str, str]]] = []

        def generate(self, messages: list[dict[str, str]]) -> str:
            self.messages.append(messages)
            return "Обсудите состояние животного с ветеринарным врачом."

    async def scenario() -> None:
        generator = Recorder()
        app = ConversationService(
            ConversationPipeline(generator, "Ветеринарный помощник"),
            OCR("Кот, 8 лет. Гемоглобин 120 г/л"),
            rate_limit_seconds=0,
        )
        try:
            preview = await app.image(1, 1, b"image", caption="Кот, объясни анализ")
            assert preview.confirmation_token
            await app.confirm(1, 1, preview.confirmation_token)
            await app.text(1, 1, "Собака, 2 года. Плохо ест")
            assert len(generator.messages) == 2
            assert generator.messages[-1] == [
                {"role": "system", "content": "Ветеринарный помощник"},
                {"role": "user", "content": "Собака, 2 года. Плохо ест"},
            ]
            assert len(app._sessions[(1, 1)].history) == 2
        finally:
            await app.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("prior_document", [False, True])
def test_urgent_new_patient_clears_old_document_and_invalidates_inflight_reply(
    prior_document: bool,
) -> None:
    from veterinary_helper.pipeline import ConversationPipeline

    started, release = threading.Event(), threading.Event()

    class Generator:
        def generate(self, messages: list[dict[str, str]]) -> str:
            if "Кот часто чешется" in messages[-1]["content"]:
                started.set()
                release.wait(2)
            return "Обратитесь в ветеринарную клинику для осмотра животного."

    async def scenario() -> None:
        app = ConversationService(
            ConversationPipeline(Generator(), "Ветеринарный помощник"),
            OCR("Кот. Гемоглобин 120 г/л"),
            rate_limit_seconds=0,
        )
        try:
            if prior_document:
                preview = await app.image(1, 1, b"image", caption="Кот, объясни анализ")
                assert preview.confirmation_token
                await app.confirm(1, 1, preview.confirmation_token)
            pending = asyncio.create_task(app.text(1, 1, "Кот часто чешется"))
            while not started.is_set():
                await asyncio.sleep(0.001)
            urgent = await app.text(1, 1, "Собака не может дышать")
            assert "клиник" in urgent.text
            assert app._sessions[(1, 1)].history == []
            release.set()
            assert (await pending).text == EXPIRED
            assert app._sessions[(1, 1)].history == []
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())


def test_help_question_after_symptoms_reaches_model_without_restarting_dialogue() -> None:
    from veterinary_helper.pipeline import ConversationPipeline

    class Recorder:
        def __init__(self) -> None:
            self.messages: list[list[dict[str, str]]] = []

        def generate(self, messages: list[dict[str, str]]) -> str:
            self.messages.append(messages)
            return "Обсудите состояние животного с ветеринарным врачом."

    async def scenario() -> None:
        generator = Recorder()
        app = ConversationService(
            ConversationPipeline(generator, "Ветеринарный помощник"),
            None,
            rate_limit_seconds=0,
        )
        turns = [
            "Кот, 8 лет. Громко кричит при мочеиспускании",
            "Повторяется. Запах мочи резкий. Впервые",
            "Чем сейчас коту помочь",
        ]
        try:
            for index, turn in enumerate(turns, 1):
                reply = await app.text(1, 1, turn)
                assert len(generator.messages) == index
                assert reply.text == "Обсудите состояние животного с ветеринарным врачом."
            current = generator.messages[-1][-1]["content"]
            assert all(turn in current for turn in turns)
            await app.text(1, 1, "Чем сейчас собаке помочь?")
            assert len(generator.messages) == len(turns)
            assert app._sessions[(1, 1)].history == []
            await app.text(1, 1, "Что делать?")
            assert len(generator.messages) == len(turns)
        finally:
            await app.close()

    asyncio.run(scenario())


def test_end_clears_only_own_context_and_cancel_still_preserves_history() -> None:
    async def scenario() -> None:
        pipeline = Pipeline()
        app = service(pipeline)
        try:
            await app.text(1, 10, "Кот, 8 лет. Зуд")
            await app.text(1, 20, "Собака, 2 года. Плохой аппетит")
            preview = await app.image(1, 10, b"image")
            request = app.capture_request(1, 10)
            ended = app.end(1, 10)
            assert ended.route == "dialogue_ended"
            assert "Диалог завершён" in ended.text
            assert not app.is_request_current(request)
            assert preview.confirmation_token
            stale = await app.confirm(1, 10, preview.confirmation_token)
            assert stale.text == EXPIRED and stale.route is None
            await app.text(1, 10, "Новый вопрос о кролике")
            assert pipeline.calls[-1][1] == []
            app.cancel(1, 10)
            await app.text(1, 10, "Продолжение о кролике")
            assert len(pipeline.calls[-1][1]) == 2
            await app.text(1, 20, "Продолжение о собаке")
            assert len(pipeline.calls[-1][1]) == 2
            assert "Собака" in pipeline.calls[-1][1][0]["content"]
        finally:
            await app.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "kind", ["text_error", "ocr_error", "image_error", "text_timeout", "image_timeout"]
)
def test_end_suppresses_late_failures_and_timeouts(kind: str) -> None:
    from veterinary_helper.ocr import OCRError

    started, release = threading.Event(), threading.Event()

    class FaultyPipeline(Pipeline):
        def reply(self, text: str, **kwargs: Any) -> PipelineResult:
            started.set()
            release.wait(2)
            raise RuntimeError("PRIVATE-MODEL-ERROR")

    class FaultyOCR(OCR):
        def extract(self, path: Path) -> OCRResult:
            started.set()
            release.wait(2)
            if kind == "ocr_error":
                raise OCRError("unavailable", "Распознавание недоступно.")
            raise RuntimeError("PRIVATE-OCR-ERROR")

    async def scenario() -> None:
        app = service(FaultyPipeline(), FaultyOCR(), request_timeout_seconds=0.15)
        try:
            operation = (
                app.text(1, 1, "Кот: зуд") if kind.startswith("text") else app.image(1, 1, b"image")
            )
            pending = asyncio.create_task(operation)
            while not started.is_set():
                await asyncio.sleep(0.001)
            app.end(1, 1)
            if not kind.endswith("timeout"):
                release.set()
            result = await pending
            assert result.route == "cancelled"
            assert "PRIVATE" not in result.text
            assert app._sessions[(1, 1)].history == []
            assert app._sessions[(1, 1)].pending is None
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())
