from __future__ import annotations

import pytest

from startup_ops_agent.errors import ToolError
from startup_ops_agent.store import RunStore
from startup_ops_agent.tools import build_registry
from startup_ops_agent.tools.registry import ToolRegistry, ToolSpec, validate_arguments
from startup_ops_agent.types import ToolCall


@pytest.fixture
def registry(settings, tmp_path):
    return build_registry(settings, RunStore(tmp_path / "run"))


def test_surface_is_small_and_typed(registry):
    names = {spec.name for spec in registry.specs()}
    assert names == {
        "search_knowledge",
        "query_metrics",
        "lookup_customer",
        "create_ticket",
        "draft_email",
        "send_email",
        "issue_refund",
    }
    for spec in registry.specs():
        assert spec.parameters["type"] == "object"
        assert spec.parameters["additionalProperties"] is False
        assert spec.description


def test_gated_tools_are_the_ones_that_leave_or_spend(registry):
    gated = {spec.name for spec in registry.specs() if spec.risk in {"external", "money"}}
    assert gated == {"send_email", "issue_refund"}


def test_unknown_tool_is_a_structured_error(registry):
    result = registry.execute(ToolCall(id="1", name="delete_everything", arguments={}))
    assert not result.ok
    assert result.error_code == "unknown_tool"
    assert "query_metrics" in (result.hint or "")


def test_missing_argument_is_rejected_with_the_required_list(registry):
    result = registry.execute(ToolCall(id="1", name="query_metrics", arguments={}))
    assert not result.ok
    assert result.error_code == "invalid_arguments"
    assert "metric" in (result.hint or "")


def test_wrong_type_is_rejected(registry):
    result = registry.execute(
        ToolCall(id="1", name="query_metrics", arguments={"metric": "mrr", "months": "six"})
    )
    assert not result.ok
    assert result.error_code == "invalid_arguments"


def test_unknown_argument_is_rejected(registry):
    result = registry.execute(
        ToolCall(id="1", name="query_metrics", arguments={"metric": "mrr", "range": 3})
    )
    assert not result.ok
    assert "range" in result.error


def test_enum_is_enforced(registry):
    result = registry.execute(
        ToolCall(id="1", name="create_ticket", arguments={"title": "Something broke", "priority": "P9"})
    )
    assert not result.ok
    assert "P0" in result.error


def test_a_crashing_handler_becomes_a_tool_error_not_a_crash():
    def boom(arguments, context):
        raise RuntimeError("handler bug")

    spec = ToolSpec(
        name="boom",
        description="always fails",
        parameters={"type": "object", "properties": {}, "required": []},
        risk="read",
        handler=boom,
    )
    registry = ToolRegistry([spec], context=None)  # type: ignore[arg-type]
    result = registry.execute(ToolCall(id="1", name="boom", arguments={}))
    assert not result.ok
    assert result.error_code == "tool_crashed"
    assert "handler bug" in result.error


def test_validate_arguments_reports_every_problem_kind():
    spec = ToolSpec(
        name="t",
        description="d",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer", "minimum": 2, "maximum": 4}},
            "required": ["a"],
        },
        risk="read",
        handler=lambda a, c: None,
    )
    with pytest.raises(ToolError):
        validate_arguments(spec, {"a": 9})
    with pytest.raises(ToolError):
        validate_arguments(spec, {"a": 3, "b": 1})
    validate_arguments(spec, {"a": 3})
