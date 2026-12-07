"""Handoff agent: creates a verified handoff and tells the patient exactly what
happened. Fixed templates only; it never claims that staff have replied, and
it confirms a handoff only after the database did.
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from app.ai.handoff.models import Handoff, HandoffKind
from app.ai.handoff.service import HandoffService
from app.ai.language import Language
from app.ai.llm.providers.base import ChatMessage

Outcome = Literal["handoff_created", "handoff_exists", "handoff_failed", "awaiting_staff"]

_STATUS: dict[str, dict[Language, str]] = {
    "pending": {"en": "waiting for a staff member", "roman_ur": "staff member ka intezar hai",
                "ur": "عملے کے رکن کا انتظار ہے"},
    "reopened": {"en": "waiting for a staff member", "roman_ur": "staff member ka intezar hai",
                 "ur": "عملے کے رکن کا انتظار ہے"},
    "assigned": {"en": "assigned to a staff member", "roman_ur": "ek staff member ko de di gayi hai",
                 "ur": "عملے کے ایک رکن کو دے دی گئی ہے"},
    "in_progress": {"en": "being handled by a staff member", "roman_ur": "staff member is par kaam kar raha hai",
                    "ur": "عملے کا رکن اس پر کام کر رہا ہے"},
}

T: dict[str, dict[Language, str]] = {
    "created": {
        "en": "I've passed your request to our clinic staff. A team member will reply to you here "
              "in this chat. You don't need to repeat your message.",
        "roman_ur": "Main ne aap ki darkhwast clinic staff ko bhej di hai. Staff ka koi rukn isi chat "
                    "mein aap ko jawab dega. Aap ko apna paigham dobara likhne ki zaroorat nahi.",
        "ur": "میں نے آپ کی درخواست کلینک کے عملے کو بھیج دی ہے۔ عملے کا کوئی رکن اسی چیٹ میں آپ کو "
              "جواب دے گا۔ آپ کو اپنا پیغام دوبارہ لکھنے کی ضرورت نہیں۔",
    },
    "exists": {
        "en": "Your request is already with our clinic staff (status: {status}). They will reply here.",
        "roman_ur": "Aap ki darkhwast pehle se clinic staff ke paas hai (status: {status}). Woh yahin jawab denge.",
        "ur": "آپ کی درخواست پہلے سے کلینک کے عملے کے پاس ہے (صورتحال: {status})۔ وہ یہیں جواب دیں گے۔",
    },
    "failed": {
        "en": "I'm sorry, I couldn't pass your request to the staff right now. Please contact the "
              "clinic reception directly.",
        "roman_ur": "Maazrat, main abhi aap ki darkhwast staff ko nahi bhej saka. Meherbani karke "
                    "clinic reception se seedha raabta karein.",
        "ur": "معذرت، میں ابھی آپ کی درخواست عملے کو نہیں بھیج سکا۔ براہِ کرم کلینک کے استقبالیہ "
              "سے براہِ راست رابطہ کریں۔",
    },
    "awaiting": {
        "en": "Thanks, your message has been added for our clinic staff (status: {status}). "
              "They will reply here.",
        "roman_ur": "Shukriya, aap ka paigham clinic staff ke liye shamil kar diya gaya hai (status: {status}). "
                    "Woh yahin jawab denge.",
        "ur": "شکریہ، آپ کا پیغام کلینک کے عملے کے لیے شامل کر دیا گیا ہے (صورتحال: {status})۔ "
              "وہ یہیں جواب دیں گے۔",
    },
    "offer": {
        "en": "Would you like me to pass this to a clinic staff member? Reply YES and they will "
              "follow up here.",
        "roman_ur": "Kya main yeh clinic staff ko bhej doon? HAAN likhein, woh yahin jawab denge.",
        "ur": "کیا میں یہ کلینک کے عملے کو بھیج دوں؟ ہاں لکھیں، وہ یہیں جواب دیں گے۔",
    },
}


def status_text(handoff: Handoff, language: Language) -> str:
    return _STATUS.get(handoff.status, _STATUS["pending"])[language]


def offer_text(language: Language) -> str:
    return T["offer"][language]


def awaiting_text(handoff: Handoff, language: Language) -> str:
    return T["awaiting"][language].format(status=status_text(handoff, language))


class HandoffReply(BaseModel):
    text: str
    outcome: Outcome
    handoff: Handoff | None = None

    @property
    def handoff_required(self) -> bool:
        return self.outcome in {"handoff_created", "handoff_exists", "awaiting_staff"}


class HandoffAgent:
    name = "handoff"

    def __init__(self, service: HandoffService) -> None:
        self._service = service

    async def respond(
        self,
        message: str,
        *,
        conversation_id: UUID,
        patient_id: UUID,
        kind: HandoffKind,
        history: list[ChatMessage],
        language: Language,
    ) -> HandoffReply:
        result = await self._service.request(
            conversation_id=conversation_id, patient_id=patient_id, kind=kind, message=message, history=history
        )
        if result.failed or result.handoff is None:
            return HandoffReply(text=T["failed"][language], outcome="handoff_failed")
        if result.created:
            return HandoffReply(text=T["created"][language], outcome="handoff_created", handoff=result.handoff)
        text = T["exists"][language].format(status=status_text(result.handoff, language))
        return HandoffReply(text=text, outcome="handoff_exists", handoff=result.handoff)
