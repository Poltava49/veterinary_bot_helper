"""Best-effort chat activity with explicit ownership and bounded API calls."""

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress

from veterinary_helper import diagnostics

Key = tuple[int, int]


class TypingActivities:
    """One refresh task per chat/user; shorter concurrent requests borrow it."""

    def __init__(self, *, interval: float = 4, request_timeout: float = 2) -> None:
        if not all(math.isfinite(value) and value > 0 for value in (interval, request_timeout)):
            raise ValueError("Activity timing must be finite and positive")
        self.interval = interval
        self.request_timeout = request_timeout
        self._tasks: dict[Key, asyncio.Task[None]] = {}
        self._closed = False

    async def _refresh(self, send: Callable[[], Awaitable[object]]) -> None:
        try:
            loop = asyncio.get_running_loop()
            while True:
                started = loop.time()
                await asyncio.wait_for(send(), timeout=self.request_timeout)
                await asyncio.sleep(max(0, self.interval - (loop.time() - started)))
        except Exception as error:
            if isinstance(error, TimeoutError):
                diagnostics.record("timeout", stage="telegram_typing", code="timeout")
            # Activity must never block the answer or log request/exception data.
            logging.getLogger(__name__).warning("telegram_activity_failed")

    @staticmethod
    async def _cancel(task: asyncio.Task[None]) -> None:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    @asynccontextmanager
    async def show(self, key: Key, send: Callable[[], Awaitable[object]]) -> AsyncIterator[None]:
        if self._closed or key in self._tasks:
            yield
            return
        task = asyncio.create_task(self._refresh(send))
        self._tasks[key] = task
        try:
            yield
        finally:
            if self._tasks.get(key) is task:
                self._tasks.pop(key)
            await self._cancel(task)

    async def stop(self, key: Key) -> None:
        task = self._tasks.pop(key, None)
        if task is not None:
            await self._cancel(task)

    async def close(self) -> None:
        self._closed = True
        tasks = list(self._tasks.values())
        self._tasks.clear()
        await asyncio.gather(*(self._cancel(task) for task in tasks))
