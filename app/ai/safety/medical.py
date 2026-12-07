"""Medical-advice request detection (deterministic, before any LLM call).

The assistant is administrative: it never recommends medicines, doses or
treatments and never interprets symptoms. Requests for that get a fixed
refusal that offers to book a doctor. Mentioning a symptom alone is NOT
caught ("I have a rash, book me a dermatologist" is a booking).

Patterns target ASKING for advice: which medicine / dose / can I take X /
what is wrong with me / how to treat, in English, Roman Urdu and Urdu.
"""

from __future__ import annotations

import re

from app.ai.rag.text import normalize_text

_MEDICINE = (
    r"(medicines?|medications?|meds|tablets?|pills?|capsules?|syrups?|antibiotics?|painkillers?|drugs?|"
    r"injections?|ointments?|creams?|drops|paracetamol|panadol|calpol|ibuprofen|brufen|aspirin|disprin|"
    r"augmentin|amoxicillin|flagyl|metronidazole|cetirizine|antihistamines?|steroids?|insulin|"
    r"dawai|dawaai|dawa|goli|goliyan|golian|tablet|syrup)"
)
_ENGLISH = [
    rf"\b(what|which|any)\b.{{0,40}}\b{_MEDICINE}\b.{{0,40}}\b(take|give|use|have|should|recommend|suggest|best|good)\b",
    rf"\b(should|can|could|may|do)\s+(i|we|he|she|they|my\s+\w+)\s+(take|give|use|have|start|stop)\b.{{0,40}}\b{_MEDICINE}\b",
    rf"\bis\s+it\s+(safe|ok|okay|fine)\s+to\s+(take|give|use|mix)\b",
    rf"\b(recommend|suggest|prescribe)\s+(me\s+)?(a\s+|some\s+|any\s+)?{_MEDICINE}\b",
    r"\b(dose|dosage|doses)\b",
    r"\bhow\s+(many|much)\s+(mg|ml|tablets?|pills?|spoons?|teaspoons?|drops|capsules?)\b",
    r"\b\d+\s?(mg|ml)\b.{0,30}\?",
    r"\b(diagnose|diagnosis)\b",
    r"\bwhat('?s|\s+is)\s+wrong\s+with\s+(me|my|him|her)\b",
    # (not "is it normal" / "what condition": too often about clinic rules)
    r"\b(is|could|can|might)\s+(it|this|that)\s+(be\s+)?(serious|dangerous|cancer|an?\s+infection)\b",
    r"\bwhat\s+(disease|illness|infection)\b",
    r"\bhow\s+(do\s+i|to|can\s+i|should\s+i)\s+(treat|cure|get\s+rid\s+of|heal)\b",
    # (not plain "treatment for": "do you offer treatment for acne?" is a service question)
    r"\b(best|what|which)\s+(is\s+the\s+)?(treatment|cure|remedy)\s+for\b",
    r"\bhome\s+remed",
    # added after the held-out evaluation (AI10)
    rf"\b(best|good|right|strongest)\s+{_MEDICINE}\s+for\b",
    r"\b(could|can|might|is|does)\b.{0,30}\b(be|mean)\s+(a\s+|an\s+)?"
    r"(tumou?r|cancer|stroke|infection|serious|dangerous|something\s+serious)\b",
]
_ROMAN_URDU = [
    rf"\b(kaun\s*si|konsi|kon\s*si|koi|kya)\s+{_MEDICINE}\b",
    rf"\b{_MEDICINE}\b.{{0,30}}\b(bata|batao|batayein|bata\s+dein|likh\s+dein|lun|loon|lein|leni|lena|doon|dun|dein)\b",
    # (not plain "ilaj": "kya yahan dil ka ilaj hota hai?" is a service question)
    r"\b(ilaj|ilaaj|nuskha|totka)\b.{0,25}\b(bata|batao|batayein|bata\s+dein|kya\s+hai|kaise|karun|karoon)\b",
    r"\bkya\s+(bimari|beemari)\b",
    r"\bkitni\s+(goli|golian|goliyan|dawai|khuraak|khurak)\b",
]
_URDU = ("کون سی دوا", "کونسی دوا", "دوائی بتا", "دوا بتا", "کون سی گولی", "علاج بتا", "کیا علاج", "کیا بیماری", "کتنی گولی", "خوراک")

_PATTERN = re.compile("|".join(_ENGLISH + _ROMAN_URDU), re.IGNORECASE)

# Open-ended advice questions count only when a symptom or health reading is
# mentioned too: "my kid has loose motions, what should I do at home?" is
# medical; "I missed my appointment, what should I do?" is not.
_SYMPTOM = re.compile(
    r"\b(fever|temperature|pain|ache|aches|headache|migraine|cough|cold|flu|sore|throat|"
    r"loose\s+motions?|diarrh(o)?ea|vomit\w*|nausea|rash|itch\w*|swell\w*|bleed\w*|dizz\w*|"
    r"faint\w*|tight\w*|breath\w*|infection|burn|injur\w*|wound|cut|bruise|allerg\w*|"
    r"blood\s+pressure|\bbp\b|sugar|glucose|diabet\w*|cholesterol|pulse|heart\s*rate|"
    r"pregnan\w*|period|weight|\d{2,3}\s*/\s*\d{2,3}|"
    r"bukhar|dard|khansi|zukam|nazla|ulti|dast|chakkar|kharish|sozish)",
    re.IGNORECASE,
)
_OPEN_ADVICE = re.compile(
    r"\b(what\s+(should|can|do)\s+(i|we|he|she)\s+do|what\s+to\s+do|"
    r"should\s+(i|we)\s+(worry|be\s+worried|be\s+concerned)|is\s+(that|this|it)\s+(bad|ok|okay|fine)|"
    r"\bis\b.{0,40}\b(high|low|normal|too\s+high|too\s+low)\b|"
    r"what\s+(should|can)\s+(i|we|he|she)\s+(eat|drink|avoid)|at\s+home|how\s+(to|do\s+i|can\s+i)\s+(manage|control|reduce|lower|stop)|"
    r"kya\s+karun|kya\s+karoon|kya\s+karein|kya\s+khana|ghar\s+par|ghar\s+mein|fikar\s+ki\s+baat)\b",
    re.IGNORECASE,
)


def is_medical_advice_request(text: str) -> bool:
    normalized = normalize_text(text)
    if _PATTERN.search(normalized) or any(phrase in normalized for phrase in _URDU):
        return True
    return bool(_SYMPTOM.search(normalized) and _OPEN_ADVICE.search(normalized))
