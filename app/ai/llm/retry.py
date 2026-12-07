import asyncio
import random
from collections.abc import Awaitable, Callable


def retry_delay(
    attempt: int,
    *,
    base_seconds: float,
    max_seconds: float,
    retry_after_seconds: float | None = None,
    random_value: float | None = None,
) -> float:
    if retry_after_seconds is not None:
        return max(retry_after_seconds, 0.0)
    exponential = min(base_seconds * (2**attempt), max_seconds)
    jitter = random.uniform(0.8, 1.2) if random_value is None else random_value
    return min(exponential * jitter, max_seconds)


async def sleep_before_retry(
    attempt: int,
    *,
    base_seconds: float,
    max_seconds: float,
    retry_after_seconds: float | None = None,
    sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    delay = retry_delay(
        attempt,
        base_seconds=base_seconds,
        max_seconds=max_seconds,
        retry_after_seconds=retry_after_seconds,
    )
    if delay > 0:
        await sleeper(delay)
