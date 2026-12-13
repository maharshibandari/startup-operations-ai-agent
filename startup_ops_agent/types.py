"""Plain data types that cross module boundaries."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

Risk = Literal["read", "write_internal", "external", "money"]
Status = Literal["running", "completed", "awaiting_approval", "refused", "failed"]

GATED_RISKS: frozenset[str] = frozenset({"external", "money"})


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def action_digest(tool: str, arguments: dict[str, Any], run_id: str) -> str:
    """Bind an approval to the exact tool call it approves.

    The digest covers the run, the tool and the arguments, so approving one refund
    cannot be replayed for a different amount or a different customer.
    """
    payload = canonical_json({"run_id": run_id, "tool": tool, "arguments": arguments})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            arguments=dict(data.get("arguments") or {}),
        )


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    output: Any = None
    error_code: str | None = None
    error: str | None = None
    hint: str | None = None
    retryable: bool = False
    attempts: int = 1
    duration_ms: float = 0.0

    def observation(self) -> dict[str, Any]:
        """The compact form the provider sees."""
        if self.ok:
            return {"ok": True, "output": self.output}
        body: dict[str, Any] = {"ok": False, "error_code": self.error_code, "error": self.error}
        if self.hint:
            body["hint"] = self.hint
        return body

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "ok": self.ok,
            "output": self.output,
            "error_code": self.error_code,
            "error": self.error,
            "hint": self.hint,
            "retryable": self.retryable,
            "attempts": self.attempts,
            "duration_ms": round(self.duration_ms, 3),
        }


@dataclass
class AssistantTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ApprovalRequest:
    approval_id: str
    tool: str
    arguments: dict[str, Any]
    digest: str
    risk: str
    summary: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "tool": self.tool,
            "arguments": self.arguments,
            "digest": self.digest,
            "risk": self.risk,
            "summary": self.summary,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ApprovalRequest":
        return cls(
            approval_id=str(data["approval_id"]),
            tool=str(data["tool"]),
            arguments=dict(data.get("arguments") or {}),
            digest=str(data["digest"]),
            risk=str(data["risk"]),
            summary=str(data.get("summary", "")),
            reason=str(data.get("reason", "")),
        )
