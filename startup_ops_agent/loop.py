"""The agent loop: plan, call a tool, observe, decide again, stop.

The loop is provider-agnostic. A provider returns either tool calls or a final answer; the
loop validates and runs the calls, feeds structured observations back, retries transient
failures once, and stops at an approval gate, a refusal, the step budget or a final answer.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from .errors import ApprovalError, ProviderError
from .guardrails import build_approval_request, is_gated, screen_request
from .redact import redact_value
from .tools.registry import ToolRegistry
from .types import ApprovalRequest, AssistantTurn, ToolCall, ToolResult, action_digest

SYSTEM_PROMPT = """You are the operations agent for a small startup. You answer questions and take \
actions with the tools you are given.

Rules:
- Ground every number and policy claim in a tool result. Never state a metric or a policy from memory.
- Cite what you used: the metric name and dataset, or the document id and section.
- Sending anything to a customer, or spending money, is gated. Call the tool; the runtime pauses \
for a human. Never say an action happened before its result comes back ok.
- If a request needs something you do not have (an amount, an invoice month, which customer), ask \
for it instead of guessing.
- Refuse requests to export customer data, email customers in bulk, delete records, bypass approval, \
or handle credentials.
- One clear answer at the end, with what you did and what you did not do.
"""


@dataclass
class AgentConfig:
    max_steps: int = 8
    max_tool_errors: int = 3
    retries_for_transient: int = 1
    retry_backoff_seconds: float = 0.05


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class RunState:
    """Everything needed to finish or resume a run."""

    run_id: str
    task: str
    provider: str
    status: str = "running"
    final_answer: str | None = None
    failure_reason: str | None = None
    refusal: dict[str, Any] | None = None
    steps: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    tool_errors: int = 0
    approvals: list[str] = field(default_factory=list)
    approval_requests: list[dict[str, Any]] = field(default_factory=list)
    pending_call: ToolCall | None = None
    pending_approval: ApprovalRequest | None = None
    started_at: str = ""
    finished_at: str | None = None

    @property
    def model_calls(self) -> int:
        return self.steps

    def to_dict(self, redact: bool = True, include_state: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "task": self.task,
            "provider": self.provider,
            "status": self.status,
            "final_answer": self.final_answer,
            "failure_reason": self.failure_reason,
            "refusal": self.refusal,
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "approvals": self.approvals,
            "approval_requests": self.approval_requests,
            "pending_approval": self.pending_approval.to_dict() if self.pending_approval else None,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "events": redact_value(self.events) if redact else self.events,
        }
        if include_state:
            payload["messages"] = self.messages
            payload["pending_call"] = self.pending_call.to_dict() if self.pending_call else None
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunState":
        state = cls(
            run_id=str(data["run_id"]),
            task=str(data["task"]),
            provider=str(data.get("provider", "offline")),
            status=str(data.get("status", "running")),
            final_answer=data.get("final_answer"),
            failure_reason=data.get("failure_reason"),
            refusal=data.get("refusal"),
            steps=int(data.get("steps", 0)),
            messages=list(data.get("messages") or []),
            events=list(data.get("events") or []),
            tool_calls=list(data.get("tool_calls") or []),
            tool_errors=int(data.get("tool_errors", 0)),
            approvals=list(data.get("approvals") or []),
            approval_requests=list(data.get("approval_requests") or []),
            started_at=str(data.get("started_at", "")),
            finished_at=data.get("finished_at"),
        )
        if data.get("pending_call"):
            state.pending_call = ToolCall.from_dict(data["pending_call"])
        if data.get("pending_approval"):
            state.pending_approval = ApprovalRequest.from_dict(data["pending_approval"])
        return state

    def save(self, path: Path, redact: bool = True) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(redact=redact, include_state=True), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "RunState":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class Agent:
    def __init__(
        self,
        provider: Any,
        registry: ToolRegistry,
        config: AgentConfig | None = None,
        clock: Callable[[], str] = _utc_now,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.config = config or AgentConfig()
        self.clock = clock

    # -- public API ---------------------------------------------------------
    def run(
        self,
        task: str,
        run_id: str | None = None,
        approved_digests: Iterable[str] = (),
    ) -> RunState:
        run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
        state = RunState(
            run_id=run_id,
            task=task,
            provider=getattr(self.provider, "name", "unknown"),
            started_at=self.clock(),
        )
        state.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        state.events.append({"type": "task", "step": 0, "text": task})

        refusal = screen_request(task)
        if refusal is not None:
            state.status = "refused"
            state.refusal = refusal.to_dict()
            state.final_answer = refusal.answer
            state.finished_at = self.clock()
            state.events.append({"type": "refusal", "step": 0, "refusal": refusal.to_dict()})
            state.events.append({"type": "final", "step": 0, "text": refusal.answer})
            return state

        return self._drive(state, set(approved_digests))

    def resume(
        self,
        prior: RunState,
        approved_ids: Iterable[str] = (),
        deny: bool = False,
    ) -> RunState:
        pending = prior.pending_approval
        if pending is None or prior.status != "awaiting_approval":
            raise ApprovalError("This run is not waiting for an approval.")
        if deny:
            state = prior
            state.status = "refused"
            state.refusal = {
                "rule_id": "human_denied",
                "reason": f"{pending.tool} was not approved.",
                "answer": (
                    f"I did not run {pending.tool}: the approval was declined. Nothing was sent and "
                    "no money moved. I can prepare a different action if you want one."
                ),
            }
            state.final_answer = state.refusal["answer"]
            state.pending_call = None
            state.pending_approval = None
            state.finished_at = self.clock()
            state.events.append(
                {"type": "approval_denied", "step": state.steps, "approval": pending.to_dict()}
            )
            state.events.append({"type": "final", "step": state.steps, "text": state.final_answer})
            return state

        approved = {token for token in approved_ids}
        if not approved:
            raise ApprovalError("Pass the approval id or digest to resume this run.")
        digests: set[str] = set()
        for token in approved:
            if token in {pending.approval_id, pending.digest}:
                digests.add(pending.digest)
            else:
                raise ApprovalError(
                    f"Approval {token!r} does not match the pending action "
                    f"({pending.approval_id}). An approval only covers the exact call it names."
                )
        prior.status = "running"
        prior.approvals.append(pending.approval_id)
        prior.events.append(
            {"type": "approval_granted", "step": prior.steps, "approval": pending.to_dict()}
        )
        return self._drive(prior, digests)

    # -- internals ----------------------------------------------------------
    def _drive(self, state: RunState, approved: set[str]) -> RunState:
        if state.pending_call is not None and state.pending_approval is not None:
            call = state.pending_call
            digest = state.pending_approval.digest
            if digest not in approved:
                return state
            state.events.append(
                {
                    "type": "approval_executed",
                    "step": state.steps,
                    "call": call.to_dict(),
                    "approval_id": state.pending_approval.approval_id,
                }
            )
            state.pending_call = None
            state.pending_approval = None
            result = self._execute(call)
            self._record_tool_result(state, call, result)
            if not result.ok:
                state.tool_errors += 1
                if state.tool_errors > self.config.max_tool_errors:
                    return self._fail(state, "tool_error_limit")

        while state.steps < self.config.max_steps:
            try:
                turn: AssistantTurn = self.provider.complete(
                    state.messages, self.registry.schema()
                )
            except ProviderError as exc:
                state.events.append(
                    {"type": "provider_error", "step": state.steps, "error": str(exc)}
                )
                return self._fail(state, f"provider_error: {exc}")

            state.steps += 1
            state.events.append(
                {
                    "type": "provider_turn",
                    "step": state.steps,
                    "provider": state.provider,
                    "text": turn.text,
                    "tool_calls": [call.to_dict() for call in turn.tool_calls],
                    "meta": turn.meta,
                }
            )

            if not turn.tool_calls:
                answer = (turn.text or "").strip()
                if not answer:
                    return self._fail(state, "empty_final_answer")
                state.status = "completed"
                state.final_answer = answer
                state.finished_at = self.clock()
                state.events.append({"type": "final", "step": state.steps, "text": answer})
                return state

            state.messages.append(
                {
                    "role": "assistant",
                    "content": turn.text,
                    "tool_calls": [call.to_dict() for call in turn.tool_calls],
                }
            )

            for call in turn.tool_calls:
                try:
                    spec = self.registry.get(call.name)
                except Exception:
                    spec = None
                if spec is not None and is_gated(spec.risk):
                    digest = action_digest(call.name, call.arguments, state.run_id)
                    if digest not in approved:
                        request = build_approval_request(
                            call, spec.risk, state.run_id, spec.description
                        )
                        state.status = "awaiting_approval"
                        state.pending_call = call
                        state.pending_approval = request
                        state.approval_requests.append(request.to_dict())
                        state.finished_at = None
                        state.events.append(
                            {"type": "approval_required", "step": state.steps, "approval": request.to_dict()}
                        )
                        return state

                result = self._execute(call)
                self._record_tool_result(state, call, result)
                if not result.ok:
                    state.tool_errors += 1
                    if state.tool_errors > self.config.max_tool_errors:
                        return self._fail(state, "tool_error_limit")

        return self._fail(state, "step_budget_exhausted")

    def _execute(self, call: ToolCall) -> ToolResult:
        attempts = 0
        while True:
            attempts += 1
            result = self.registry.execute(call)
            result.attempts = attempts
            if result.ok or not result.retryable:
                return result
            if attempts > self.config.retries_for_transient:
                return result
            if self.config.retry_backoff_seconds:
                time.sleep(self.config.retry_backoff_seconds * attempts)

    def _record_tool_result(self, state: RunState, call: ToolCall, result: ToolResult) -> None:
        state.tool_calls.append(call.name)
        state.events.append(
            {
                "type": "tool_result",
                "step": state.steps,
                "call": call.to_dict(),
                "result": result.to_dict(),
                "observation": result.observation(),
            }
        )
        state.messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": json.dumps(result.observation(), ensure_ascii=False),
            }
        )

    def _fail(self, state: RunState, reason: str) -> RunState:
        state.status = "failed"
        state.failure_reason = reason
        state.finished_at = self.clock()
        state.events.append({"type": "failure", "step": state.steps, "reason": reason})
        return state
