"""Error types shared by the tools, the providers and the loop."""
from __future__ import annotations


class AgentError(Exception):
    """Base class for every error this package raises on purpose."""


class ToolError(AgentError):
    """A tool refused or failed. Goes back to the provider as an observation."""

    def __init__(
        self,
        code: str,
        message: str,
        hint: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.retryable = retryable


class GuardrailViolation(AgentError):
    """A request was refused before any tool ran."""

    def __init__(self, rule_id: str, message: str) -> None:
        super().__init__(message)
        self.rule_id = rule_id
        self.message = message


class ProviderError(AgentError):
    """A provider could not produce a turn."""


class ProviderNotConfigured(ProviderError):
    """A provider was asked for without the credentials it needs."""


class ApprovalError(AgentError):
    """An approval token did not match the action it was supposed to cover."""
