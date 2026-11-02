"""Real serialized worker timing and cancellation with content-free diagnostics."""

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from veterinary_helper import diagnostics
from veterinary_helper.conversation import (
    ConversationService,
    QueueFullError,
    WorkCancelledError,
)
from veterinary_helper.ocr import OCRError, OCRResult
from veterinary_helper.pipeline import PipelineResult


class Pipeline:
    def reply(self, text: str, **kwargs: Any) -> PipelineResult:
        return PipelineResult("PRIVATE-ANSWER", remember=True)


@pytest.fixture
def records(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    def record(event: str, **metrics: Any) -> None:
        captured.append({"event": event, **metrics})

    monkeypatch.setattr(diagnostics, "record", record)
    return captured


async def wait_for_queue(app: ConversationService, depth: int) -> None:
    async def ready() -> None:
        while app._queued != depth:
            await asyncio.sleep(0)

    await asyncio.wait_for(ready(), timeout=2)


def test_queue_wait_and_actual_worker_duration(records: list[dict[str, Any]]) -> None:
    async def scenario() -> None:
        app = ConversationService(Pipeline(), None, rate_limit_seconds=0)
        started, release = threading.Event(), threading.Event()

        def first() -> str:
            started.set()
            assert release.wait(2)
            return "PRIVATE-DOCUMENT"

        try:
            first_task = asyncio.create_task(app._work(app._session((100, 200)), first))
            assert await asyncio.to_thread(started.wait, 2)
            second_task = asyncio.create_task(
                app._work(app._session((300, 400)), lambda: "PRIVATE-SECOND")
            )
            await wait_for_queue(app, 2)
            await asyncio.sleep(0.02)
            release.set()
            assert await first_task == "PRIVATE-DOCUMENT"
            assert await second_task == "PRIVATE-SECOND"
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())
    queued = [r for r in records if r["event"] == "queued"]
    assert [r["queue_depth"] for r in queued] == [1, 2]
    started = [r for r in records if r["event"] == "started"]
    finished = [r for r in records if r["event"] == "finished"]
    assert len(started) == len(finished) == 2
    assert started[1]["queue_wait_ms"] >= 10
    assert all(r["stage"] == "pipeline" for r in started + finished)
    assert all(r["duration_ms"] >= 0 and r["code"] == "ok" for r in finished)
    assert "PRIVATE" not in json.dumps(records)
    assert not any(key in r for r in records for key in ("chat_id", "user_id", "request_id"))


def test_async_timeout_keeps_slot_until_physical_finish(records: list[dict[str, Any]]) -> None:
    async def scenario() -> None:
        app = ConversationService(Pipeline(), None, request_timeout_seconds=0.02)
        started, release = threading.Event(), threading.Event()

        def operation() -> str:
            started.set()
            assert release.wait(2)
            return "PRIVATE-LATE-ANSWER"

        try:
            task = asyncio.create_task(app._work(app._session((1, 1)), operation))
            assert await asyncio.to_thread(started.wait, 2)
            with pytest.raises(TimeoutError):
                await task
            assert app._queued == 1
            assert any(r["event"] == "timeout" and r["stage"] == "queue" for r in records)
            assert not any(r["event"] == "finished" for r in records)
        finally:
            release.set()
            await wait_for_queue(app, 0)
            await app.close()
        assert app._queued == 0

    asyncio.run(scenario())
    finished = [r for r in records if r["event"] == "finished"]
    assert len(finished) == 1
    assert finished[0]["duration_ms"] >= 15
    assert finished[0]["code"] == "ok"  # Physical completion, not delivery success.
    assert "PRIVATE" not in json.dumps(records)


def test_running_result_invalidated_by_reset_finishes_as_cancelled(
    records: list[dict[str, Any]],
) -> None:
    started, release = threading.Event(), threading.Event()

    class SlowPipeline(Pipeline):
        def reply(self, text: str, **kwargs: Any) -> PipelineResult:
            started.set()
            assert release.wait(2)
            return PipelineResult("PRIVATE-DISCARDED-ANSWER", remember=True)

    async def scenario() -> None:
        app = ConversationService(SlowPipeline(), None, rate_limit_seconds=0)
        try:
            task = asyncio.create_task(app.text(111, 222, "PRIVATE-PATIENT"))
            assert await asyncio.to_thread(started.wait, 2)
            app.reset(111, 222)
            release.set()
            result = await task
            assert result.route == "cancelled"
            assert app._session((111, 222)).history == []
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())
    finished = [r for r in records if r["event"] == "finished"]
    assert len(finished) == 1
    assert finished[0]["code"] == "cancelled"
    assert finished[0]["duration_ms"] >= 0
    assert "PRIVATE" not in json.dumps(records)


def test_cancelled_queued_operation_never_starts(records: list[dict[str, Any]]) -> None:
    async def scenario() -> None:
        app = ConversationService(Pipeline(), None, rate_limit_seconds=0)
        started, release = threading.Event(), threading.Event()
        called = []

        def first() -> None:
            started.set()
            assert release.wait(2)

        try:
            first_task = asyncio.create_task(app._work(app._session((1, 1)), first))
            assert await asyncio.to_thread(started.wait, 2)
            second_task = asyncio.create_task(
                app._work(app._session((2, 2)), lambda: called.append(True))
            )
            await wait_for_queue(app, 2)
            app.cancel(2, 2)
            release.set()
            await first_task
            with pytest.raises(WorkCancelledError):
                await second_task
            assert called == []
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())
    assert len([r for r in records if r["event"] == "started"]) == 1
    assert len([r for r in records if r["event"] == "finished"]) == 1
    cancelled = [r for r in records if r["event"] == "cancelled"]
    assert len(cancelled) == 1 and cancelled[0]["code"] == "cancelled"
    assert cancelled[0]["queue_wait_ms"] >= 0


def test_waiter_cancellation_does_not_release_worker(records: list[dict[str, Any]]) -> None:
    async def scenario() -> None:
        app = ConversationService(Pipeline(), None)
        started, release = threading.Event(), threading.Event()

        def operation() -> None:
            started.set()
            assert release.wait(2)

        try:
            task = asyncio.create_task(app._work(app._session((1, 1)), operation))
            assert await asyncio.to_thread(started.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert app._queued == 1
            assert not any(r["event"] == "finished" for r in records)
        finally:
            release.set()
            await app.close()

    asyncio.run(scenario())
    assert any(r["event"] == "cancelled" and r["stage"] == "queue" for r in records)
    assert any(r["event"] == "finished" for r in records)


@pytest.mark.parametrize("code", ["quality", "PRIVATE-TOKEN"])
def test_ocr_error_has_safe_code_and_physical_timing(
    records: list[dict[str, Any]], code: str
) -> None:
    class BadOCR:
        def extract(self, path: Path) -> OCRResult:
            raise OCRError(code, "PRIVATE-DOCUMENT-PATH")

    async def scenario() -> None:
        app = ConversationService(Pipeline(), BadOCR(), rate_limit_seconds=0)
        try:
            await app.image(100001, 200001, b"PRIVATE-IMAGE", caption="PRIVATE-QUESTION")
        finally:
            await app.close()

    asyncio.run(scenario())
    finished = [r for r in records if r["event"] == "finished"]
    assert len(finished) == 1
    assert finished[0]["stage"] == "ocr"
    assert finished[0]["code"] == ("quality" if code == "quality" else "error")
    assert finished[0]["duration_ms"] >= 0
    assert "PRIVATE" not in json.dumps(records)


def test_generic_worker_exception_is_not_logged(records: list[dict[str, Any]]) -> None:
    async def scenario() -> None:
        app = ConversationService(Pipeline(), None)

        def operation() -> None:
            raise RuntimeError("PRIVATE-API-TOKEN-and-DOCUMENT")

        try:
            with pytest.raises(RuntimeError):
                await app._work(app._session((1, 1)), operation)
        finally:
            await app.close()

    asyncio.run(scenario())
    assert any(r["event"] == "finished" and r["code"] == "error" for r in records)
    assert "PRIVATE" not in json.dumps(records)


def test_admission_rejections_are_coded(records: list[dict[str, Any]]) -> None:
    async def scenario() -> None:
        app = ConversationService(Pipeline(), None, rate_limit_seconds=10)
        session = app._session((1, 1))
        try:
            assert app._admit(session) is None
            assert app._admit(session) is not None
            session.busy = True
            assert app.availability(1, 1) is not None
            app._queued = app.max_queue_size
            with pytest.raises(QueueFullError):
                await app._work(session, lambda: None)
            app._queued = 0
        finally:
            await app.close()

    asyncio.run(scenario())
    assert [r["code"] for r in records] == ["rate_limited", "busy", "busy"]


def test_preflight_exception_has_no_content(records: list[dict[str, Any]]) -> None:
    class BrokenPipeline(Pipeline):
        def preflight(self, text: str, **kwargs: Any) -> None:
            raise RuntimeError("PRIVATE-PREFLIGHT")

    async def scenario() -> None:
        app = ConversationService(BrokenPipeline(), None)
        try:
            result = await app.text(1, 1, "PRIVATE-QUESTION")
            assert result.route == "unavailable"
        finally:
            await app.close()

    asyncio.run(scenario())
    assert any(r["stage"] == "pipeline" and r["code"] == "error" for r in records)
    assert "PRIVATE" not in json.dumps(records)
