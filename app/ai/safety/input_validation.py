"""Patient message clean-up before storage or processing."""

from __future__ import annotations

import re
import unicodedata

MAX_MESSAGE_CHARS = 1000

# Control characters except tab/newline, bidi overrides and zero-width
# characters: invisible text is a common way to smuggle instructions.
_INVISIBLE = re.compile("[\x00-\x08\x0b-\x1f\x7f​-‏‪-‮⁠-⁤﻿]")
_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def sanitize_message(text: str) -> str:
    """Remove invisible/control characters, tidy whitespace, cap length."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", text)
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()[:MAX_MESSAGE_CHARS]
