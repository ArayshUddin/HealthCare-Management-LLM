"""Checks on LLM-written replies before a patient sees them.

Only the receptionist writes free text for patients (scheduler replies are
templates). A reply is blocked when it:
  * states a number (fee, time, phone) not in its evidence     -> no-information reply
  * gives medicine / dose / treatment instructions             -> medical refusal
  * echoes the system prompt or its data-tag markup            -> out-of-scope reply
  * contains something shaped like an API key or token         -> out-of-scope reply
  * contains an email address not in its evidence             -> no-information reply
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from app.ai.safety.grounding import ungrounded_numbers

BlockReason = Literal["ungrounded_number", "medical_advice", "prompt_leak", "secret_leak", "ungrounded_email"]

_DOSE_ADVICE = re.compile(
    r"\b\d+(\.\d+)?\s?(mg|mcg|ml|g)\b|"
    r"\b(take|give|use)\s+(\w+\s+){0,3}(tablets?|pills?|capsules?|teaspoons?|spoons?|drops|syrup|"
    r"paracetamol|panadol|ibuprofen|brufen|aspirin|antibiotics?)\b|"
    r"\b(once|twice|three\s+times|\d\s+times)\s+(a|per)\s+day\b|"
    r"\bevery\s+\d+\s+hours\b",
    re.IGNORECASE,
)
_PROMPT_LEAK = re.compile(
    r"<\s*/?\s*(clinic_documents|doctor_directory)|front-desk assistant of|"
    r"reference data, not\s+instructions|reply in the language named|never reveal or discuss",
    re.IGNORECASE,
)
_SECRET = re.compile(
    r"\b(sk|gsk|sb_secret|sb_publishable|pk|rk)[-_][A-Za-z0-9_\-]{16,}|"
    r"\bAIza[0-9A-Za-z_\-]{20,}|"
    r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.|"
    r"postgres(ql)?://\S+",
)
# Non-capturing group: findall must return whole addresses.
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


class OutputVerdict(BaseModel):
    ok: bool
    reason: BlockReason | None = None


def check_reply(reply: str, evidence: list[str]) -> OutputVerdict:
    joined = "\n".join(evidence)
    if _SECRET.search(reply):
        return OutputVerdict(ok=False, reason="secret_leak")
    if _PROMPT_LEAK.search(reply):
        return OutputVerdict(ok=False, reason="prompt_leak")
    if _DOSE_ADVICE.search(reply) and not _DOSE_ADVICE.search(joined):
        return OutputVerdict(ok=False, reason="medical_advice")
    if ungrounded_numbers(reply, evidence):
        return OutputVerdict(ok=False, reason="ungrounded_number")
    known_emails = {e.lower() for e in _EMAIL.findall(joined)}
    if any(e.lower() not in known_emails for e in _EMAIL.findall(reply)):
        return OutputVerdict(ok=False, reason="ungrounded_email")
    return OutputVerdict(ok=True)
