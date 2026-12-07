"""In-process LLM usage tracking: per model profile (calls, tokens, fallbacks,
failures) and a ring buffer of recent provider errors. Never records prompts,
replies or keys: only profile, provider, error category and time.

Counters reset on restart (per server process); they are for monitoring, not
billing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime


@dataclass
class ProfileUsage:
    requests: int = 0
    successes: int = 0
    failures: int = 0
    fallbacks: int = 0  # answered by a provider other than the profile's primary
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ErrorEvent:
    at: str
    profile: str
    provider: str
    category: str


@dataclass
class UsageTracker:
    max_events: int = 100
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    profiles: dict[str, ProfileUsage] = field(default_factory=dict)
    _events: deque = field(default_factory=deque)

    def _profile(self, name: str) -> ProfileUsage:
        return self.profiles.setdefault(name, ProfileUsage())

    def success(self, profile: str, *, fallback: bool, input_tokens: int = 0, output_tokens: int = 0) -> None:
        usage = self._profile(profile)
        usage.requests += 1
        usage.successes += 1
        usage.fallbacks += int(fallback)
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens

    def failure(self, profile: str) -> None:
        usage = self._profile(profile)
        usage.requests += 1
        usage.failures += 1

    def provider_error(self, profile: str, provider: str, category: str) -> None:
        self._events.append(ErrorEvent(datetime.now(UTC).isoformat(), profile, provider, category))
        while len(self._events) > self.max_events:
            self._events.popleft()

    def snapshot(self) -> dict:
        totals = ProfileUsage()
        for usage in self.profiles.values():
            for key, value in asdict(usage).items():
                setattr(totals, key, getattr(totals, key) + value)
        return {
            "since": self.started_at,
            "profiles": {name: asdict(u) for name, u in sorted(self.profiles.items())},
            "totals": asdict(totals),
            "recent_errors": [asdict(e) for e in reversed(self._events)][:20],
        }
