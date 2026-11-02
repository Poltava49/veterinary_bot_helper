"""Allowlisted Telegram failures; request methods and exceptions are never serialized."""

import asyncio
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import Any

from veterinary_helper import diagnostics


def telegram_error_code(error: BaseException) -> str:
    """Inspect exception types only, importing aiogram solely at explicit runtime."""
    from aiogram.exceptions import (
        TelegramAPIError,
        TelegramBadRequest,
        TelegramConflictError,
        TelegramForbiddenError,
        TelegramNetworkError,
        TelegramRetryAfter,
        TelegramUnauthorizedError,
    )

    if isinstance(error, TimeoutError):
        return "timeout"
    for exception, code in (
        (TelegramRetryAfter, "rate_limit"),
        (TelegramUnauthorizedError, "auth"),
        (TelegramForbiddenError, "auth"),
        (TelegramConflictError, "conflict"),
        (TelegramNetworkError, "network"),
        (TelegramBadRequest, "bad_request"),
        (TelegramAPIError, "api_error"),
    ):
        if isinstance(error, exception):
            return code
    return "error"


async def observe_request(
    make_request: Callable[[Any, Any], Awaitable[Any]], bot: Any, method: Any
) -> Any:
    """Catch polling failures even when aiogram handles and retries them internally.

    Send/download/typing are measured at their application boundary. Observe
    GetMe/SetMyCommands here so startup failures retain their Telegram cause.
    """
    from aiogram.methods import GetMe, GetUpdates, SetMyCommands

    if isinstance(method, GetUpdates):
        stage = "telegram_polling"
    elif isinstance(method, (GetMe, SetMyCommands)):
        stage = "startup"
    else:
        return await make_request(bot, method)
    started = monotonic()
    try:
        result = await make_request(bot, method)
    except asyncio.CancelledError:
        # Normal polling shutdown is not a network failure.
        raise
    except Exception as error:
        diagnostics.record(
            "error",
            stage=stage,
            code=telegram_error_code(error),
            duration_ms=(monotonic() - started) * 1000,
        )
        raise
    diagnostics.record("finished", stage=stage, duration_ms=(monotonic() - started) * 1000)
    return result
