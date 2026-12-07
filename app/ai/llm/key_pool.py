import asyncio
import hashlib
import time
from dataclasses import dataclass
from typing import Callable

from pydantic import SecretStr

from app.ai.llm.errors import NoAvailableAPIKeyError


@dataclass(frozen=True, repr=False)
class APIKeyLease:
    key_id: str
    secret: SecretStr


@dataclass
class _KeyState:
    lease: APIKeyLease
    cooldown_until: float = 0.0
    disabled: bool = False
    failures: int = 0


@dataclass(frozen=True)
class APIKeyHealth:
    key_id: str
    failure_count: int
    available: bool
    cooling_down: bool
    disabled: bool


@dataclass(frozen=True)
class APIKeyPoolStatus:
    configured_keys: int
    available_keys: int
    cooling_down_keys: int
    disabled_keys: int
    keys: tuple[APIKeyHealth, ...]


class APIKeyPool:
    def __init__(
        self,
        provider: str,
        keys: list[str],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._provider = provider
        self._clock = clock
        self._states: list[_KeyState] = []
        seen: set[str] = set()
        for raw_key in keys:
            key = raw_key.strip()
            if not key or key in seen:
                continue
            seen.add(key)
            key_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
            self._states.append(
                _KeyState(lease=APIKeyLease(key_id=key_id, secret=SecretStr(key)))
            )
        self._next_index = 0
        self._lock = asyncio.Lock()

    @property
    def key_count(self) -> int:
        return len(self._states)

    async def acquire(self) -> APIKeyLease:
        async with self._lock:
            if not self._states:
                raise NoAvailableAPIKeyError(self._provider)

            now = self._clock()
            for offset in range(len(self._states)):
                index = (self._next_index + offset) % len(self._states)
                state = self._states[index]
                if not state.disabled and state.cooldown_until <= now:
                    self._next_index = (index + 1) % len(self._states)
                    return state.lease

            cooldowns = [
                state.cooldown_until - now
                for state in self._states
                if not state.disabled and state.cooldown_until > now
            ]
            retry_after = min(cooldowns) if cooldowns else None
            raise NoAvailableAPIKeyError(self._provider, retry_after)

    async def mark_success(self, key_id: str) -> None:
        async with self._lock:
            state = self._find(key_id)
            state.failures = 0

    async def mark_rate_limited(self, key_id: str, cooldown_seconds: float) -> None:
        async with self._lock:
            state = self._find(key_id)
            state.failures += 1
            state.cooldown_until = max(
                state.cooldown_until,
                self._clock() + max(cooldown_seconds, 0.0),
            )

    async def mark_invalid(self, key_id: str) -> None:
        async with self._lock:
            state = self._find(key_id)
            state.disabled = True
            state.failures += 1

    async def status(self) -> APIKeyPoolStatus:
        async with self._lock:
            now = self._clock()
            disabled = sum(state.disabled for state in self._states)
            cooling_down = sum(
                not state.disabled and state.cooldown_until > now
                for state in self._states
            )
            return APIKeyPoolStatus(
                configured_keys=len(self._states),
                available_keys=len(self._states) - disabled - cooling_down,
                cooling_down_keys=cooling_down,
                disabled_keys=disabled,
                keys=tuple(
                    APIKeyHealth(
                        key_id=state.lease.key_id,
                        failure_count=state.failures,
                        available=(
                            not state.disabled and state.cooldown_until <= now
                        ),
                        cooling_down=(
                            not state.disabled and state.cooldown_until > now
                        ),
                        disabled=state.disabled,
                    )
                    for state in self._states
                ),
            )

    def _find(self, key_id: str) -> _KeyState:
        for state in self._states:
            if state.lease.key_id == key_id:
                return state
        raise KeyError("Unknown API key identifier.")


def parse_api_keys(value: SecretStr) -> list[str]:
    raw = value.get_secret_value()
    return [part.strip() for part in raw.replace("\n", ",").split(",") if part.strip()]
