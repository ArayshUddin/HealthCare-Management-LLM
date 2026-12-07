"""MOCK chat completer for tests: scripted outputs, recorded calls."""

from __future__ import annotations

from app.ai.llm.providers.base import ChatCompletionResponse


class ScriptedLLM:
    def __init__(self, *outputs: str | Exception) -> None:
        self.outputs = list(outputs)
        self.calls: list = []

    async def complete(self, profile_name, request):
        self.calls.append((profile_name, request))
        if not self.outputs:
            raise AssertionError("ScriptedLLM: unexpected extra LLM call")
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return ChatCompletionResponse(content=output, provider="mock", model="mock")
