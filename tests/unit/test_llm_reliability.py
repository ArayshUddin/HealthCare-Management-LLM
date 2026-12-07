import asyncio

from app.ai.llm.circuit_breaker import CircuitBreaker
from app.ai.llm.retry import retry_delay


def test_circuit_breaker_opens_and_allows_one_recovery_probe() -> None:
    now = [10.0]
    breaker = CircuitBreaker(
        failure_threshold=2,
        recovery_seconds=5,
        clock=lambda: now[0],
    )

    async def exercise() -> tuple[bool, bool, bool, str]:
        await breaker.record_failure()
        await breaker.record_failure()
        blocked_while_open = await breaker.allow_request()
        now[0] += 5
        recovery_probe = await breaker.allow_request()
        concurrent_probe = await breaker.allow_request()
        await breaker.record_success()
        return blocked_while_open, recovery_probe, concurrent_probe, await breaker.state()

    blocked, probe, second_probe, state = asyncio.run(exercise())

    assert blocked is False
    assert probe is True
    assert second_probe is False
    assert state == "closed"


def test_retry_delay_respects_retry_after_and_caps_exponential_backoff() -> None:
    assert retry_delay(
        0,
        base_seconds=1,
        max_seconds=3,
        retry_after_seconds=4,
    ) == 4
    assert retry_delay(
        5,
        base_seconds=1,
        max_seconds=3,
        random_value=1,
    ) == 3
