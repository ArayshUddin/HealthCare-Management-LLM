class LLMProviderError(RuntimeError):
    def __init__(
        self,
        provider: str,
        category: str,
        message: str,
        *,
        retryable: bool,
        fallback_allowed: bool,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.category = category
        self.retryable = retryable
        self.fallback_allowed = fallback_allowed
        self.retry_after_seconds = retry_after_seconds


class NoAvailableAPIKeyError(LLMProviderError):
    def __init__(self, provider: str, retry_after_seconds: float | None = None) -> None:
        super().__init__(
            provider,
            "keys_unavailable",
            f"No active API keys are available for provider '{provider}'.",
            retryable=False,
            fallback_allowed=True,
            retry_after_seconds=retry_after_seconds,
        )


class LLMRequestFailedError(RuntimeError):
    def __init__(self, profile_name: str, failures: list[str]) -> None:
        details = "; ".join(failures) or "No configured provider could serve the request."
        super().__init__(f"LLM profile '{profile_name}' failed: {details}")
        self.profile_name = profile_name
        self.failures = tuple(failures)
