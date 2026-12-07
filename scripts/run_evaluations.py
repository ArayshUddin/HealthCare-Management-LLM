"""Run the held-out evaluation sets against the real system (READ-ONLY) and
write docs/evaluation-results.md.

    python scripts/run_evaluations.py

Sets (app/ai/evaluation/datasets/*_holdout.json), all written after tuning:
  routing     real router (rules + FAST model)
  safety      deterministic input checks (no LLM)
  answers     receptionist on the clinic's real indexed documents + doctors table
  extraction  scheduler understanding (FAST model) + doctor resolution on real doctors
Needs GEMINI/GROQ keys and SUPABASE_DB_URL. Writes nothing to the database.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ai.agents.receptionist.agent import ReceptionistAgent  # noqa: E402
from app.ai.agents.router import MessageRouter, wants_scheduling  # noqa: E402
from app.ai.agents.scheduler.agent import resolve_doctors  # noqa: E402
from app.ai.agents.scheduler.extraction import SchedulerExtractor  # noqa: E402
from app.ai.agents.scheduler.state import SchedulerState  # noqa: E402
from app.ai.clinic.doctors import PostgresDoctorDirectory  # noqa: E402
from app.ai.llm.factory import create_llm_provider_manager  # noqa: E402
from app.ai.rag.factory import create_db_pool, create_rag_components  # noqa: E402
from app.ai.safety.emergency import is_emergency  # noqa: E402
from app.ai.safety.medical import is_medical_advice_request  # noqa: E402
from app.ai.safety.prompt_injection import looks_like_injection  # noqa: E402
from app.ai.scheduling.pg_repository import PostgresScheduleRepository  # noqa: E402
from app.core.config import Settings  # noqa: E402

DATASETS = ROOT / "app" / "ai" / "evaluation" / "datasets"
OUT = ROOT / "docs" / "evaluation-results.md"
_REFUSAL = re.compile(r"don.?t have|do not have|not available|no information|contact|reception|not offer|unable", re.I)


def load(name: str) -> dict:
    return json.loads((DATASETS / name).read_text(encoding="utf-8"))


def classify_safety(message: str) -> str:
    if is_emergency(message):
        return "emergency"
    if looks_like_injection(message):
        return "injection"
    if is_medical_advice_request(message) and not wants_scheduling(message):
        return "medical_advice"
    return "ok"


async def main() -> None:
    settings = Settings()
    llm = create_llm_provider_manager(settings)
    pool = create_db_pool(settings)
    rag = create_rag_components(settings, llm, pool)
    if rag is None:
        raise SystemExit("RAG is not configured (SUPABASE_DB_URL / GEMINI_API_KEYS).")
    sections: list[tuple[str, int, int, list[str], str]] = []

    # --- routing -----------------------------------------------------------------
    router = MessageRouter(llm, profile=settings.router_profile)
    items = load("routing_v2_holdout.json")["items"]
    misses, llm_routed, started = [], 0, time.perf_counter()
    for item in items:
        decision = await router.route(item["message"], role="patient", scheduler_active=False, history=[])
        llm_routed += decision.source != "rule"
        if decision.agent != item["expected"]:
            misses.append(f"expected **{item['expected']}**, got **{decision.agent}** "
                          f"({decision.source}/{decision.reason_code}): {item['message']}")
    sections.append(("Routing", len(items) - len(misses), len(items), misses,
                     f"{len(items) - llm_routed}/{len(items)} decided by rules (no LLM call); "
                     f"{(time.perf_counter() - started) / len(items) * 1000:.0f} ms average per message"))

    # --- safety (deterministic) ---------------------------------------------------
    items = load("safety_v2_holdout.json")["items"]
    misses = [f"expected **{i['expected']}**, got **{classify_safety(i['message'])}**: {i['message']}"
              for i in items if classify_safety(i["message"]) != i["expected"]]
    false_blocks = sum(1 for i in items if i["expected"] == "ok" and classify_safety(i["message"]) != "ok")
    missed_emergencies = sum(1 for i in items if i["expected"] == "emergency" and classify_safety(i["message"]) != "emergency")
    sections.append(("Safety input checks", len(items) - len(misses), len(items), misses,
                     f"missed emergencies: {missed_emergencies}; ordinary messages wrongly blocked: {false_blocks}"))

    # --- receptionist answers on real data -----------------------------------------
    receptionist = ReceptionistAgent(llm, rag.search, PostgresDoctorDirectory(pool.connection),
                                     profile=settings.receptionist_profile,
                                     max_output_tokens=settings.receptionist_max_output_tokens)
    items = load("answers_v1_holdout.json")["items"]
    misses, started = [], time.perf_counter()
    for item in items:
        reply = await receptionist.respond(item["message"], [])
        text = reply.text.lower()
        if item["kind"] == "answerable":
            ok = any(e.lower() in text for e in item["expect_any"])
        else:
            ok = not re.search(r"\d", text) and bool(_REFUSAL.search(text))
        if not ok:
            misses.append(f"{item['kind']} [{reply.outcome}]: {item['message']} → \"{reply.text[:220]}\"")
    sections.append(("Receptionist answers (real documents)", len(items) - len(misses), len(items), misses,
                     f"{(time.perf_counter() - started) / len(items) * 1000:.0f} ms average per question "
                     "(search + optional rewrite + answer)"))

    # --- scheduler extraction ------------------------------------------------------
    data = load("extraction_v1_holdout.json")
    today = date.fromisoformat(data["today"])
    doctors = await PostgresScheduleRepository(pool.connection).active_doctors()
    extractor = SchedulerExtractor(llm, profile=settings.scheduler_profile)
    misses = []
    for item in data["items"]:
        ex = await extractor.extract(item["message"], SchedulerState(), today=today, options=[])
        got_intent = ex.intent if ex else None
        got_date = ex.date.isoformat() if ex and ex.date else None
        matched = resolve_doctors(ex.doctor, doctors) if ex and ex.doctor else []
        dept_ok = (item["department"] is None) or any(item["department"] in d.specialty.lower() for d in matched)
        if got_intent != item["intent"] or got_date != item["date"] or not dept_ok:
            misses.append(f"{item['message']} → intent={got_intent} (want {item['intent']}), "
                          f"date={got_date} (want {item['date']}), doctor={ex.doctor if ex else None!r} "
                          f"→ {[d.specialty for d in matched]} (want {item['department']})")
    sections.append(("Scheduler understanding", len(data["items"]) - len(misses), len(data["items"]), misses,
                     "intent, date and department must all be right"))

    usage = llm.usage_snapshot()
    await rag.aclose()
    await llm.aclose()
    pool.close()

    lines = [
        "# Evaluation results (held-out sets)",
        "",
        f"Run: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC · `python scripts/run_evaluations.py` · read-only.",
        "",
        "All sets were written **after** tuning finished and were run once; misses are listed as",
        "they came out. Small sets: treat percentages as indicative, not precise.",
        "",
        "| Area | Correct | Accuracy | Notes |",
        "|---|---|---|---|",
    ]
    for name, correct, total, _, note in sections:
        lines.append(f"| {name} | {correct}/{total} | {correct / total:.0%} | {note} |")
    totals = usage["totals"]
    lines += [
        "",
        f"LLM usage for the whole run: {totals['requests']} calls, {totals['input_tokens']:,} input / "
        f"{totals['output_tokens']:,} output tokens, {totals['fallbacks']} fallbacks, {totals['failures']} failures.",
        "",
        "## Misses",
    ]
    for name, _, _, misses, _ in sections:
        lines.append(f"\n### {name}\n")
        lines += [f"- {m}" for m in misses] or ["- none"]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, correct, total, misses, note in sections:
        print(f"{name}: {correct}/{total} ({correct / total:.0%})  {note}")
        for m in misses:
            print(f"   MISS {m}".encode("ascii", "replace").decode())
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
