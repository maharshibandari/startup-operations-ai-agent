"""The one interface every provider implements.

A provider turns the message history plus the tool schemas into either tool calls or a final
answer. Nothing else. The loop, the guardrails, the trace and the evals are shared, so a
different model changes one file's worth of behaviour, not the system.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..types import AssistantTurn


@runtime_checkable
class Provider(Protocol):
    name: str

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        ...
