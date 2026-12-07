"""LIVE routing evaluation with the real FAST model (no database).

Prints accuracy, the rule/LLM split and every miss; asserts a minimum
accuracy. Skipped unless RUN_LIVE_TESTS=1.

    $env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_routing_eval_live.py -s
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path

import pytest

from app.ai.agents.router import MessageRouter
from app.ai.llm.factory import create_llm_provider_manager
from app.core.config import Settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="live test: set RUN_LIVE_TESTS=1"
)
DATASET = Path(__file__).resolve().parents[2] / "app" / "ai" / "evaluation" / "datasets" / "routing_v1.json"
MIN_ACCURACY = 0.85


def test_routing_accuracy_live() -> None:
    items = json.loads(DATASET.read_text(encoding="utf-8"))["items"]
    settings = Settings()
    llm = create_llm_provider_manager(settings)
    router = MessageRouter(llm, profile=settings.router_profile)

    async def run():
        results = []
        for item in items:
            started = time.perf_counter()
            decision = await router.route(item["message"], role="patient", scheduler_active=False, history=[])
            results.append((item, decision, (time.perf_counter() - started) * 1000))
        await llm.aclose()
        return results

    results = asyncio.run(run())
    correct = sum(d.agent == item["expected"] for item, d, _ in results)
    sources = Counter(d.source for _, d, _ in results)
    llm_ms = [ms for _, d, ms in results if d.source == "llm"]
    accuracy = correct / len(results)

    print(f"\nrouting accuracy: {correct}/{len(results)} = {accuracy:.0%}")
    print(f"decided by: {dict(sources)}  (LLM calls: {sources['llm'] + sources['fallback']})")
    if llm_ms:
        print(f"LLM route latency: avg {sum(llm_ms) / len(llm_ms):.0f} ms, max {max(llm_ms):.0f} ms")
    for per_agent in ("scheduler", "receptionist", "handoff"):
        subset = [(i, d) for i, d, _ in results if i["expected"] == per_agent]
        print(f"  {per_agent:<13} {sum(d.agent == per_agent for _, d in subset)}/{len(subset)}")
    for item, decision, _ in results:
        if decision.agent != item["expected"]:
            print(f"  MISS [{decision.source}/{decision.reason_code}] expected={item['expected']} "
                  f"got={decision.agent}: {item['message'].encode('ascii', 'replace').decode()}")
    assert accuracy >= MIN_ACCURACY
