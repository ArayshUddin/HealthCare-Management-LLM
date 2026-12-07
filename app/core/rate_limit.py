"""Sliding-window rate limiting.

In-memory: correct for a single server process. Running several instances
needs a shared store (e.g. Redis or a Postgres table) behind the same
interface; not added until deployment requires it.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable

from fastapi import HTTPException, Request, status

MAX_TRACKED_KEYS = 20_000


class RateLimiter:
    def __init__(
        self,
        limits: list[tuple[int, float]],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """``limits``: (max requests, window seconds) pairs, all enforced."""
        self._limits = [(count, window) for count, window in limits if count > 0]
        self._longest = max((w for _, w in self._limits), default=0.0)
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def hit(self, key: str) -> float | None:
        """Record a request. Returns None if allowed, else seconds to wait."""
        if not self._limits:
            return None
        now = self._clock()
        hits = self._hits.setdefault(key, deque())
        while hits and hits[0] <= now - self._longest:
            hits.popleft()
        for count, window in self._limits:
            in_window = sum(1 for t in hits if t > now - window)
            if in_window >= count:
                oldest = next(t for t in hits if t > now - window)
                return max(oldest + window - now, 0.0)
        hits.append(now)
        if len(self._hits) > MAX_TRACKED_KEYS:
            self._prune(now)
        return None

    def _prune(self, now: float) -> None:
        self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > now - self._longest}


class RateLimits:
    """The app's limiters, built from settings (see Settings: *_limit_*)."""

    def __init__(self, settings, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.chat = RateLimiter(
            [(settings.chat_limit_per_minute, 60), (settings.chat_limit_per_day, 86_400)], clock=clock
        )
        self.ip = RateLimiter([(settings.ip_limit_per_minute, 60)], clock=clock)
        self.admin = RateLimiter([(settings.admin_limit_per_minute, 60)], clock=clock)
        self.trust_forwarded_for = settings.trust_forwarded_for


def enforce(limiter: RateLimiter, key: str) -> None:
    wait = limiter.hit(key)
    if wait is not None:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many requests. Please wait a moment and try again.",
            headers={"Retry-After": str(max(1, math.ceil(wait)))},
        )


def client_ip(request: Request, *, trust_forwarded_for: bool = False) -> str:
    if trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
