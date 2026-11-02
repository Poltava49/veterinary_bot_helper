"""Typing activity lifecycle without Telegram, model runtime or network calls."""

import asyncio
import logging
from collections import defaultdict

import pytest

from veterinary_helper.activity import TypingActivities

KEY = (7, 7)
OTHER = (8, 8)
INTERVAL = 0.005


def test_refreshes_while_body_runs_and_stops_on_exit() -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=0.1)
        refreshed = asyncio.Event()
        calls = 0

        async def send() -> None:
            nonlocal calls
            calls += 1
            if calls >= 3:
                refreshed.set()

        async with activities.show(KEY, send):
            await asyncio.wait_for(refreshed.wait(), 1)
        finished = calls
        await asyncio.sleep(INTERVAL * 3)
        assert calls == finished
        await activities.close()

    asyncio.run(scenario())


def test_api_failure_does_not_interrupt_body_or_log_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=0.1)
        attempted = asyncio.Event()
        calls = 0

        async def send() -> None:
            nonlocal calls
            calls += 1
            attempted.set()
            raise RuntimeError("SECRET-TOKEN-and-private-medical-text")

        async with activities.show(KEY, send):
            await asyncio.wait_for(attempted.wait(), 1)
            await asyncio.sleep(INTERVAL * 3)
            assert calls == 1
        await activities.close()

    with caplog.at_level(logging.DEBUG):
        asyncio.run(scenario())
    assert "SECRET" not in caplog.text
    assert "private-medical-text" not in caplog.text


def test_hanging_action_times_out_without_interrupting_body() -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=0.01)
        cancelled = asyncio.Event()
        calls = 0

        async def send() -> None:
            nonlocal calls
            calls += 1
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        async with activities.show(KEY, send):
            await asyncio.wait_for(cancelled.wait(), 1)
            assert calls == 1
        await activities.close()

    asyncio.run(scenario())


def test_stop_cancels_inflight_action_and_is_idempotent() -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=5)
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def send() -> None:
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        async with activities.show(KEY, send):
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.wait_for(activities.stop(KEY), 0.1)
            assert cancelled.is_set()
            await activities.stop(KEY)
        await activities.close()

    asyncio.run(scenario())


def test_stopping_one_user_does_not_stop_another() -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=0.1)
        both_started = asyncio.Event()
        other_refreshed = asyncio.Event()
        counts: defaultdict[tuple[int, int], int] = defaultdict(int)

        async def send(key: tuple[int, int]) -> None:
            counts[key] += 1
            if all(counts[item] >= 1 for item in (KEY, OTHER)):
                both_started.set()
            if counts[OTHER] >= 3:
                other_refreshed.set()

        async with (
            activities.show(KEY, lambda: send(KEY)),
            activities.show(OTHER, lambda: send(OTHER)),
        ):
            await asyncio.wait_for(both_started.wait(), 1)
            await activities.stop(KEY)
            stopped = counts[KEY]
            await asyncio.wait_for(other_refreshed.wait(), 1)
            assert counts[KEY] == stopped
        await activities.close()

    asyncio.run(scenario())


def test_overlapping_nonowner_cannot_stop_existing_activity() -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=0.1)
        started, refreshed = asyncio.Event(), asyncio.Event()
        owner_calls = 0
        other_calls = 0

        async def owner() -> None:
            nonlocal owner_calls
            owner_calls += 1
            started.set()
            if owner_calls >= 3:
                refreshed.set()

        async def nonowner() -> None:
            nonlocal other_calls
            other_calls += 1

        async with activities.show(KEY, owner):
            await asyncio.wait_for(started.wait(), 1)
            async with activities.show(KEY, nonowner):
                await asyncio.sleep(0)
            await asyncio.wait_for(refreshed.wait(), 1)
            assert other_calls == 0
        await activities.close()

    asyncio.run(scenario())


def test_stale_owner_exit_cannot_stop_replacement_activity() -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=0.1)
        old_started, replacement_refreshed = asyncio.Event(), asyncio.Event()
        new_calls = 0

        async def old_send() -> None:
            old_started.set()

        async def new_send() -> None:
            nonlocal new_calls
            new_calls += 1
            if new_calls >= 3:
                replacement_refreshed.set()

        old_scope = activities.show(KEY, old_send)
        await old_scope.__aenter__()
        try:
            await asyncio.wait_for(old_started.wait(), 1)
            await activities.stop(KEY)
            async with activities.show(KEY, new_send):
                await old_scope.__aexit__(None, None, None)
                await asyncio.wait_for(replacement_refreshed.wait(), 1)
        finally:
            await activities.close()

    asyncio.run(scenario())


def test_handler_cancellation_cleans_up_its_activity() -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=5)
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def send() -> None:
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        async def handler() -> None:
            async with activities.show(KEY, send):
                await asyncio.Future()

        task = asyncio.create_task(handler())
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()
        await activities.close()

    asyncio.run(scenario())


def test_close_stops_all_users_and_prevents_new_tasks() -> None:
    async def scenario() -> None:
        activities = TypingActivities(interval=INTERVAL, request_timeout=5)
        started: set[tuple[int, int]] = set()
        cancelled: set[tuple[int, int]] = set()
        both_started = asyncio.Event()
        new_calls = 0

        async def send(key: tuple[int, int]) -> None:
            started.add(key)
            if started == {KEY, OTHER}:
                both_started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.add(key)

        async def should_not_run() -> None:
            nonlocal new_calls
            new_calls += 1

        async with (
            activities.show(KEY, lambda: send(KEY)),
            activities.show(OTHER, lambda: send(OTHER)),
        ):
            await asyncio.wait_for(both_started.wait(), 1)
            await asyncio.wait_for(activities.close(), 0.1)
            assert cancelled == {KEY, OTHER}
            await activities.close()
        async with activities.show(KEY, should_not_run):
            await asyncio.sleep(INTERVAL * 3)
        assert new_calls == 0

    asyncio.run(scenario())
