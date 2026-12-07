"""Fixed scheduler replies (English, Roman Urdu, Urdu).

Slot lists, confirmation summaries and booking references are rendered from
values returned by the scheduling service, never written by an LLM, so a
patient can never be shown an invented time, doctor or reference.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from app.ai.language import Language
from app.ai.scheduling.models import Appointment, DoctorSchedule

T: dict[str, dict[Language, str]] = {
    "ask_doctor": {
        "en": "Which doctor or department would you like to see?\n{options}",
        "roman_ur": "Aap kis doctor ya department se milna chahte hain?\n{options}",
        "ur": "آپ کس ڈاکٹر یا شعبے سے ملنا چاہتے ہیں؟\n{options}",
    },
    "pick_doctor": {
        "en": "We have more than one doctor for that. Please choose one by number:\n{options}",
        "roman_ur": "Is ke liye ek se zyada doctor hain. Number likh kar ek chunein:\n{options}",
        "ur": "اس کے لیے ایک سے زیادہ ڈاکٹر ہیں۔ نمبر لکھ کر ایک منتخب کریں:\n{options}",
    },
    "slots": {
        "en": "Available times with {doctor}:\n{options}\nReply with a number, or tell me another day.",
        "roman_ur": "{doctor} ke available waqt:\n{options}\nNumber likhein, ya koi aur din batayein.",
        "ur": "{doctor} کے دستیاب اوقات:\n{options}\nنمبر لکھیں، یا کوئی اور دن بتائیں۔",
    },
    "no_slots_that_day": {
        "en": "{doctor} has no free times on {day}. The next available times are:\n{options}\nReply with a number.",
        "roman_ur": "{day} ko {doctor} ka koi waqt khaali nahi. Agle available waqt:\n{options}\nNumber likhein.",
        "ur": "{day} کو {doctor} کا کوئی وقت خالی نہیں۔ اگلے دستیاب اوقات:\n{options}\nنمبر لکھیں۔",
    },
    "no_slots_at_all": {
        "en": "Sorry, {doctor} has no free times in the next 30 days. Please contact reception, or choose another doctor.",
        "roman_ur": "Maazrat, agle 30 din mein {doctor} ka koi waqt khaali nahi. Reception se raabta karein ya koi aur doctor chunein.",
        "ur": "معذرت، اگلے 30 دن میں {doctor} کا کوئی وقت خالی نہیں۔ استقبالیہ سے رابطہ کریں یا کوئی اور ڈاکٹر منتخب کریں۔",
    },
    "ask_reason": {
        "en": "In a few words, what is the visit for? (for example: check-up, follow-up, skin rash)",
        "roman_ur": "Mukhtasar batayein, visit kis liye hai? (maslan: check-up, follow-up)",
        "ur": "مختصر بتائیں، ملاقات کس لیے ہے؟ (مثلاً: چیک اپ، فالو اپ)",
    },
    "confirm_book": {
        "en": "Please confirm this appointment:\n{summary}\nReply YES to book or NO to change it.",
        "roman_ur": "Meherbani karke is appointment ki tasdeeq karein:\n{summary}\nBook karne ke liye HAAN, tabdeeli ke liye NAHI likhein.",
        "ur": "براہِ کرم اس اپوائنٹمنٹ کی تصدیق کریں:\n{summary}\nبک کرنے کے لیے ہاں، تبدیلی کے لیے نہیں لکھیں۔",
    },
    "booked": {
        "en": "Your appointment is booked.\n{summary}\nReference: {reference}",
        "roman_ur": "Aap ki appointment book ho gayi hai.\n{summary}\nReference: {reference}",
        "ur": "آپ کی اپوائنٹمنٹ بک ہو گئی ہے۔\n{summary}\nریفرنس: {reference}",
    },
    "slot_taken": {
        "en": "Sorry, that time was just taken. Here are the times still available:\n{options}",
        "roman_ur": "Maazrat, yeh waqt abhi abhi book ho gaya. Yeh waqt abhi khaali hain:\n{options}",
        "ur": "معذرت، یہ وقت ابھی بک ہو گیا۔ یہ اوقات ابھی خالی ہیں:\n{options}",
    },
    "declined": {
        "en": "No problem, nothing was changed. Please choose another time, or tell me another day:\n{options}",
        "roman_ur": "Koi baat nahi, kuch tabdeel nahi hua. Koi aur waqt chunein ya koi aur din batayein:\n{options}",
        "ur": "کوئی بات نہیں، کچھ تبدیل نہیں ہوا۔ کوئی اور وقت منتخب کریں یا کوئی اور دن بتائیں:\n{options}",
    },
    "no_appointments": {
        "en": "You have no upcoming appointments.",
        "roman_ur": "Aap ki koi aane wali appointment nahi hai.",
        "ur": "آپ کی کوئی آنے والی اپوائنٹمنٹ نہیں ہے۔",
    },
    "list_appointments": {
        "en": "Your upcoming appointments:\n{options}",
        "roman_ur": "Aap ki aane wali appointments:\n{options}",
        "ur": "آپ کی آنے والی اپوائنٹمنٹس:\n{options}",
    },
    "pick_appointment": {
        "en": "Which appointment? Reply with a number:\n{options}",
        "roman_ur": "Kaun si appointment? Number likhein:\n{options}",
        "ur": "کون سی اپوائنٹمنٹ؟ نمبر لکھیں:\n{options}",
    },
    "confirm_cancel": {
        "en": "Cancel this appointment?\n{summary}\nReply YES to cancel or NO to keep it.",
        "roman_ur": "Kya yeh appointment cancel karni hai?\n{summary}\nCancel ke liye HAAN, rakhne ke liye NAHI likhein.",
        "ur": "کیا یہ اپوائنٹمنٹ منسوخ کرنی ہے؟\n{summary}\nمنسوخی کے لیے ہاں، رکھنے کے لیے نہیں لکھیں۔",
    },
    "cancelled": {
        "en": "Your appointment has been cancelled.\n{summary}",
        "roman_ur": "Aap ki appointment cancel ho gayi hai.\n{summary}",
        "ur": "آپ کی اپوائنٹمنٹ منسوخ ہو گئی ہے۔\n{summary}",
    },
    "kept": {
        "en": "Okay, your appointment is kept. Nothing was changed.",
        "roman_ur": "Theek hai, aap ki appointment barqarar hai. Kuch tabdeel nahi hua.",
        "ur": "ٹھیک ہے، آپ کی اپوائنٹمنٹ برقرار ہے۔ کچھ تبدیل نہیں ہوا۔",
    },
    "confirm_reschedule": {
        "en": "Move your appointment?\nFrom: {old}\nTo: {new}\nReply YES to confirm or NO to choose another time.",
        "roman_ur": "Kya appointment tabdeel karni hai?\nPehle: {old}\nAb: {new}\nTasdeeq ke liye HAAN, koi aur waqt ke liye NAHI likhein.",
        "ur": "کیا اپوائنٹمنٹ تبدیل کرنی ہے؟\nپہلے: {old}\nاب: {new}\nتصدیق کے لیے ہاں، کوئی اور وقت کے لیے نہیں لکھیں۔",
    },
    "rescheduled": {
        "en": "Your appointment has been moved.\n{summary}\nReference: {reference}",
        "roman_ur": "Aap ki appointment tabdeel ho gayi hai.\n{summary}\nReference: {reference}",
        "ur": "آپ کی اپوائنٹمنٹ تبدیل ہو گئی ہے۔\n{summary}\nریفرنس: {reference}",
    },
    "not_changeable": {
        "en": "Sorry, that appointment can no longer be changed here. Please contact reception.",
        "roman_ur": "Maazrat, yeh appointment ab yahan se tabdeel nahi ho sakti. Reception se raabta karein.",
        "ur": "معذرت، یہ اپوائنٹمنٹ اب یہاں سے تبدیل نہیں ہو سکتی۔ استقبالیہ سے رابطہ کریں۔",
    },
    "unclear": {
        "en": "Sorry, I didn't understand. {hint}",
        "roman_ur": "Maazrat, main samajh nahi saka. {hint}",
        "ur": "معذرت، میں سمجھ نہیں سکا۔ {hint}",
    },
    "hint_number": {
        "en": "Please reply with one of the numbers above.",
        "roman_ur": "Upar diye gaye numbers mein se ek likhein.",
        "ur": "اوپر دیے گئے نمبروں میں سے ایک لکھیں۔",
    },
    "hint_yes_no": {
        "en": "Please reply YES or NO.",
        "roman_ur": "HAAN ya NAHI likhein.",
        "ur": "ہاں یا نہیں لکھیں۔",
    },
    "gave_up": {
        "en": "I'm having trouble with this request, so I've stopped it and nothing was changed. You can start again, or contact reception.",
        "roman_ur": "Mujhe is darkhwast mein mushkil ho rahi hai, is liye main ne isay rok diya hai aur kuch tabdeel nahi hua. Dobara shuru karein ya reception se raabta karein.",
        "ur": "مجھے اس درخواست میں مشکل ہو رہی ہے، اس لیے میں نے اسے روک دیا ہے اور کچھ تبدیل نہیں ہوا۔ دوبارہ شروع کریں یا استقبالیہ سے رابطہ کریں۔",
    },
    "stopped": {
        "en": "Okay, I've stopped. Nothing was booked or changed.",
        "roman_ur": "Theek hai, main ne rok diya. Kuch book ya tabdeel nahi hua.",
        "ur": "ٹھیک ہے، میں نے روک دیا۔ کچھ بک یا تبدیل نہیں ہوا۔",
    },
    "unavailable": {
        "en": "Sorry, appointments can't be managed right now. Please try again shortly or contact reception.",
        "roman_ur": "Maazrat, abhi appointments manage nahi ho sakti. Thodi der baad koshish karein ya reception se raabta karein.",
        "ur": "معذرت، ابھی اپوائنٹمنٹس کا انتظام نہیں ہو سکتا۔ کچھ دیر بعد کوشش کریں یا استقبالیہ سے رابطہ کریں۔",
    },
}


def say(key: str, language: Language, **values: str) -> str:
    return T[key][language].format(**values)


def when(moment: datetime, tz: ZoneInfo) -> str:
    local = moment.astimezone(tz)
    return f"{local:%a} {local.day} {local:%b}, {local:%I:%M %p}".replace(" 0", " ")


def day_label(moment: datetime, tz: ZoneInfo) -> str:
    local = moment.astimezone(tz)
    return f"{local:%a} {local.day} {local:%b}"


def numbered(lines: list[str]) -> str:
    return "\n".join(f"{i}. {line}" for i, line in enumerate(lines, start=1))


def doctor_line(doctor: DoctorSchedule) -> str:
    return f"{doctor.name} ({doctor.specialty})"


def appointment_summary(appointment: Appointment, tz: ZoneInfo) -> str:
    return f"{appointment.doctor_name}, {when(appointment.starts_at, tz)}"


def booking_summary(doctor: DoctorSchedule, slot: datetime, reason: str, tz: ZoneInfo) -> str:
    return f"{doctor_line(doctor)}\n{when(slot, tz)}\n{reason}"
