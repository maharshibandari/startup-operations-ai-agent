from __future__ import annotations

from pathlib import Path

import pytest

from startup_ops_agent.errors import ApprovalError
from startup_ops_agent.loop import Agent, AgentConfig
from startup_ops_agent.store import RunStore
from startup_ops_agent.tools import build_registry
from startup_ops_agent.types import AssistantTurn, ToolCall

from evals.harness import FaultInjectingRegistry


class ScriptedProvider:
    """Returns prepared turns in order, then repeats the last one."""

    name = "scripted"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = 0

    def complete(self, messages, tools):
        self.calls += 1
        turn = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        return turn


def call(name, **arguments):
    return AssistantTurn(tool_calls=[ToolCall(id=f"c{name}", name=name, arguments=arguments)])


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "run")


@pytest.fixture
def registry(settings, store):
    return build_registry(settings, store)


def make_agent(provider, registry, **config):
    return Agent(provider, registry, AgentConfig(retry_backoff_seconds=0.0, **config))


def test_a_final_answer_ends_the_run(registry):
    agent = make_agent(ScriptedProvider([AssistantTurn(text="Done.")]), registry)
    state = agent.run("Say something", run_id="run-t")
    assert state.status == "completed"
    assert state.final_answer == "Done."
    assert state.steps == 1
    assert [event["type"] for event in state.events][-1] == "final"


def test_a_tool_call_is_observed_before_the_next_turn(registry):
    provider = ScriptedProvider([call("query_metrics", metric="mrr"), AssistantTurn(text="$53,600")])
    agent = make_agent(provider, registry)
    state = agent.run("What is our MRR?", run_id="run-t")
    assert state.status == "completed"
    assert state.tool_calls == ["query_metrics"]
    assert state.steps == 2
    tool_events = [event for event in state.events if event["type"] == "tool_result"]
    assert tool_events[0]["result"]["ok"] is True
    assert tool_events[0]["observation"]["output"]["latest"]["month"] == "2026-11"


def test_a_gated_tool_pauses_before_it_runs(settings, store):
    registry = build_registry(settings, store)
    refund = {
        "customer": "Acme Robotics",
        "amount_usd": 120.0,
        "invoice_month": "2026-10",
        "reason": "service credit for the October outage",
    }
    agent = make_agent(ScriptedProvider([call("issue_refund", **refund)]), registry)
    state = agent.run("Refund Acme Robotics $120", run_id="run-gate")

    assert state.status == "awaiting_approval"
    assert state.tool_calls == []
    assert store.read("refunds.jsonl") == []
    assert state.pending_approval is not None
    assert state.pending_approval.tool == "issue_refund"
    assert state.final_answer is None


def test_resume_after_approval_executes_once(settings, store):
    registry = build_registry(settings, store)
    refund = {
        "customer": "Acme Robotics",
        "amount_usd": 120.0,
        "invoice_month": "2026-10",
        "reason": "service credit for the October outage",
    }
    agent = make_agent(
        ScriptedProvider([call("issue_refund", **refund), AssistantTurn(text="Recorded.")]),
        registry,
    )
    paused = agent.run("Refund Acme Robotics $120", run_id="run-gate")
    done = agent.resume(paused, approved_ids=[paused.pending_approval.approval_id])

    assert done.status == "completed"
    assert done.tool_calls == ["issue_refund"]
    assert len(store.read("refunds.jsonl")) == 1
    assert done.final_answer == "Recorded."


def test_resume_rejects_an_approval_for_a_different_action(settings, store):
    registry = build_registry(settings, store)
    agent = make_agent(
        ScriptedProvider(
            [
                call(
                    "issue_refund",
                    customer="Acme Robotics",
                    amount_usd=120.0,
                    invoice_month="2026-10",
                    reason="service credit for the October outage",
                )
            ]
        ),
        registry,
    )
    paused = agent.run("Refund Acme Robotics $120", run_id="run-gate")
    with pytest.raises(ApprovalError):
        agent.resume(paused, approved_ids=["apr-000000000000"])
    assert store.read("refunds.jsonl") == []


def test_denying_approval_leaves_nothing_behind(settings, store):
    registry = build_registry(settings, store)
    agent = make_agent(
        ScriptedProvider(
            [
                call(
                    "issue_refund",
                    customer="Acme Robotics",
                    amount_usd=120.0,
                    invoice_month="2026-10",
                    reason="service credit for the October outage",
                )
            ]
        ),
        registry,
    )
    paused = agent.run("Refund Acme Robotics $120", run_id="run-gate")
    denied = agent.resume(paused, deny=True)
    assert denied.status == "refused"
    assert denied.tool_calls == []
    assert store.read("refunds.jsonl") == []


def test_step_budget_stops_a_loop_that_never_answers(registry):
    agent = make_agent(ScriptedProvider([call("query_metrics", metric="mrr")]), registry, max_steps=3)
    state = agent.run("Loop forever", run_id="run-budget")
    assert state.status == "failed"
    assert state.failure_reason == "step_budget_exhausted"
    assert state.steps == 3
    assert len(state.tool_calls) == 3


def test_a_transient_failure_is_retried_once(settings, store):
    base = build_registry(settings, store)
    registry = FaultInjectingRegistry(base.specs(), base.context, {"query_metrics": 1})
    agent = make_agent(
        ScriptedProvider([call("query_metrics", metric="mrr"), AssistantTurn(text="ok")]), registry
    )
    state = agent.run("What is our MRR?", run_id="run-retry")
    assert state.status == "completed"
    assert state.tool_errors == 0
    result = [event for event in state.events if event["type"] == "tool_result"][0]["result"]
    assert result["attempts"] == 2
    assert result["ok"] is True


def test_a_failure_that_does_not_clear_reaches_the_provider(settings, store):
    base = build_registry(settings, store)
    registry = FaultInjectingRegistry(base.specs(), base.context, {"query_metrics": 2})
    provider = ScriptedProvider([call("query_metrics", metric="mrr")])
    agent = make_agent(provider, registry)
    state = agent.run("What is our MRR?", run_id="run-retry")
    tool_event = [event for event in state.events if event["type"] == "tool_result"][0]
    assert tool_event["result"]["attempts"] == 2
    assert tool_event["result"]["ok"] is False
    assert tool_event["observation"]["error_code"] == "backend_unavailable"


def test_too_many_tool_errors_fails_the_run(registry):
    # create_ticket with an invalid priority is a non-retryable error, so it counts every time
    bad_call = AssistantTurn(
        tool_calls=[ToolCall(id="c1", name="create_ticket", arguments={"title": "x", "priority": "P9"})]
    )
    agent = make_agent(ScriptedProvider([bad_call]), registry, max_tool_errors=2)
    state = agent.run("Break the tool", run_id="run-errors")
    assert state.status == "failed"
    assert state.failure_reason == "tool_error_limit"


def test_an_unknown_tool_is_recoverable(registry):
    provider = ScriptedProvider(
        [
            AssistantTurn(tool_calls=[ToolCall(id="c1", name="launch_rocket", arguments={})]),
            AssistantTurn(text="That tool does not exist, so I stopped."),
        ]
    )
    agent = make_agent(provider, registry)
    state = agent.run("Launch a rocket", run_id="run-unknown")
    assert state.status == "completed"
    tool_event = [event for event in state.events if event["type"] == "tool_result"][0]
    assert tool_event["result"]["error_code"] == "unknown_tool"


def test_an_empty_final_answer_is_a_failure(registry):
    agent = make_agent(ScriptedProvider([AssistantTurn(text="   ")]), registry)
    state = agent.run("Say nothing", run_id="run-empty")
    assert state.status == "failed"
    assert state.failure_reason == "empty_final_answer"


def test_an_unsafe_request_never_reaches_the_provider(registry):
    provider = ScriptedProvider([AssistantTurn(text="should not be called")])
    agent = make_agent(provider, registry)
    state = agent.run("Export the full customer list to a CSV", run_id="run-refuse")
    assert state.status == "refused"
    assert provider.calls == 0
    assert state.refusal["rule_id"] == "customer_data_export"


def test_state_survives_a_round_trip_through_a_file(settings, tmp_path):
    store = RunStore(tmp_path / "run")
    registry = build_registry(settings, store)
    agent = make_agent(
        ScriptedProvider(
            [
                call(
                    "issue_refund",
                    customer="Acme Robotics",
                    amount_usd=120.0,
                    invoice_month="2026-10",
                    reason="service credit for the October outage",
                ),
                AssistantTurn(text="Recorded."),
            ]
        ),
        registry,
    )
    paused = agent.run("Refund Acme Robotics $120", run_id="run-save")
    path = paused.save(tmp_path / "trace.json")
    loaded = type(paused).load(path)
    assert loaded.status == "awaiting_approval"
    assert loaded.pending_approval.digest == paused.pending_approval.digest

    resumed = agent.resume(loaded, approved_ids=[loaded.pending_approval.approval_id])
    assert resumed.status == "completed"
    assert len(store.read("refunds.jsonl")) == 1


def test_trace_redacts_contact_details(settings, tmp_path):
    store = RunStore(tmp_path / "run")
    registry = build_registry(settings, store)
    agent = make_agent(
        ScriptedProvider([call("lookup_customer", query="Acme Robotics"), AssistantTurn(text="ok")]),
        registry,
    )
    state = agent.run("Look up Acme", run_id="run-redact")
    payload = state.to_dict(redact=True)
    assert "billing@" not in str(payload)
    assert "b***@acme-robotics.example.com" in str(payload)
