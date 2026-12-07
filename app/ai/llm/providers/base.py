from typing import Literal, Protocol

from pydantic import BaseModel, Field

from app.ai.llm.key_pool import APIKeyPoolStatus

MessageRole = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    role: MessageRole
    content: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, gt=0)


class ProviderChatRequest(ChatCompletionRequest):
    model: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, le=2.0)
    max_output_tokens: int = Field(gt=0)
    timeout_seconds: float = Field(gt=0)


class TokenUsage(BaseModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class ChatCompletionResponse(BaseModel):
    content: str
    provider: str
    model: str
    usage: TokenUsage | None = None


class LLMProvider(Protocol):
    name: str
    key_count: int

    async def complete(
        self, request: ProviderChatRequest
    ) -> ChatCompletionResponse: ...

    async def key_status(self) -> APIKeyPoolStatus: ...

    async def aclose(self) -> None: ...
