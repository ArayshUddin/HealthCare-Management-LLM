"""Flag document text that tries to instruct the model.

Retrieved content is always treated as data by the prompt layer; this check is
an extra guard that keeps obviously hostile chunks out of retrieval results.
Flagged chunks are still stored (for admin review) but never retrieved.
Patterns are shared with the chat input check (app/ai/safety).
"""

from app.ai.safety.prompt_injection import looks_like_injection

__all__ = ["looks_like_injection"]
