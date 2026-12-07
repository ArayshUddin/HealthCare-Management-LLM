import asyncio
import time
from typing import Callable, Literal

CircuitState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    def __init__(
        self,
        *,
        failure_threshold: int,
        recovery_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._clock = clock
        self._state: CircuitState = "closed"
        self._failures = 0
        self._open_until = 0.0
        self._probe_in_flight = False
        self._lock = asyncio.Lock()

    async def allow_request(self) -> bool:
        async with self._lock:
            if self._state == "closed":
                return True
            if self._state == "open":
                if self._clock() < self._open_until:
                    return False
                self._state = "half_open"
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
            return True

    async def record_success(self) -> None:
        async with self._lock:
            self._state = "closed"
            self._failures = 0
            self._open_until = 0.0
            self._probe_in_flight = False

    async def record_failure(self, retry_after_seconds: float | None = None) -> None:
        async with self._lock:
            self._failures += 1
            self._probe_in_flight = False
            if (
                self._state == "half_open"
                or self._failures >= self._failure_threshold
                or retry_after_seconds is not None
            ):
                self._state = "open"
                self._open_until = self._clock() + max(
                    self._recovery_seconds,
                    retry_after_seconds or 0.0,
                )

    async def state(self) -> CircuitState:
        async with self._lock:
            if self._state == "open" and self._clock() >= self._open_until:
                return "half_open"
            return self._state
