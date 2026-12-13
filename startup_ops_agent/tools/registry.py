"""Tool specs, argument validation and dispatch.

Validation is strict on purpose. A model that invents an argument or sends a string where a
number belongs gets a structured error with a hint, which is a recoverable observation, not
a crash. That is the difference between an agent loop and a script.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..errors import ToolError
from ..store import RunStore
from ..types import Risk, ToolCall, ToolResult


@dataclass
class ToolContext:
    store: RunStore
    data_dir: Path
    meta: dict[str, Any] = field(default_factory=dict)


Handler = Callable[[dict[str, Any], ToolContext], Any]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    risk: Risk
    handler: Handler

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def validate_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> None:
    """Raise ToolError with a fixable hint when arguments do not fit the schema."""
    schema = spec.parameters
    properties: dict[str, Any] = schema.get("properties", {})
    required: list[str] = list(schema.get("required", []))

    unknown = sorted(set(arguments) - set(properties))
    if unknown:
        raise ToolError(
            "invalid_arguments",
            f"{spec.name} does not take argument(s): {', '.join(unknown)}.",
            hint=f"Valid arguments for {spec.name}: {', '.join(sorted(properties))}.",
        )

    missing = [name for name in required if name not in arguments]
    if missing:
        raise ToolError(
            "invalid_arguments",
            f"{spec.name} is missing required argument(s): {', '.join(missing)}.",
            hint=f"Required arguments for {spec.name}: {', '.join(required)}.",
        )

    for name, value in arguments.items():
        rule = properties[name]
        expected = rule.get("type")
        if expected and not _type_ok(value, expected):
            raise ToolError(
                "invalid_arguments",
                f"{spec.name}.{name} must be of type {expected}, got {type(value).__name__}.",
                hint=f"Example: {name}={rule.get('example', rule.get('default', '...'))}",
            )
        if "enum" in rule and value not in rule["enum"]:
            raise ToolError(
                "invalid_arguments",
                f"{spec.name}.{name} must be one of: {', '.join(map(str, rule['enum']))}.",
            )
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in rule and value < rule["minimum"]:
                raise ToolError(
                    "invalid_arguments",
                    f"{spec.name}.{name} must be >= {rule['minimum']}, got {value}.",
                )
            if "maximum" in rule and value > rule["maximum"]:
                raise ToolError(
                    "invalid_arguments",
                    f"{spec.name}.{name} must be <= {rule['maximum']}, got {value}.",
                )
        if isinstance(value, str):
            if "minLength" in rule and len(value.strip()) < rule["minLength"]:
                raise ToolError(
                    "invalid_arguments",
                    f"{spec.name}.{name} is too short (min {rule['minLength']} characters).",
                )


class ToolRegistry:
    def __init__(self, specs: list[ToolSpec], context: ToolContext) -> None:
        self._specs = {spec.name: spec for spec in specs}
        self.context = context

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def get(self, name: str) -> ToolSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise ToolError(
                "unknown_tool",
                f"There is no tool called {name!r}.",
                hint=f"Available tools: {', '.join(sorted(self._specs))}.",
            ) from None

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def schema(self) -> list[dict[str, Any]]:
        return [spec.schema() for spec in self._specs.values()]

    def risk_of(self, name: str) -> Risk:
        return self.get(name).risk

    def execute(self, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        try:
            spec = self.get(call.name)
            validate_arguments(spec, call.arguments)
            output = spec.handler(call.arguments, self.context)
            result = ToolResult(call_id=call.id, name=call.name, ok=True, output=output)
        except ToolError as exc:
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error_code=exc.code,
                error=exc.message,
                hint=exc.hint,
                retryable=exc.retryable,
            )
        except Exception as exc:  # noqa: BLE001 - a tool bug must not kill the run
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error_code="tool_crashed",
                error=f"{type(exc).__name__}: {exc}",
                hint="This is a bug in the tool, not in the request. Report it, do not retry blindly.",
            )
        result.duration_ms = (time.perf_counter() - started) * 1000
        return result
