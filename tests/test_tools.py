from __future__ import annotations

import json

import pytest

from startup_ops_agent.errors import ToolError
from startup_ops_agent.store import RunStore
from startup_ops_agent.tools.actions import (
    REFUND_CEILING_USD,
    REFUND_OPS_LIMIT_USD,
    create_ticket,
    draft_email,
    issue_refund,
    send_email,
)
from startup_ops_agent.tools.docs import load_chunks, search
from startup_ops_agent.tools.metrics import find_customer, load_rows, query_metric
from startup_ops_agent.tools.registry import ToolContext


@pytest.fixture
def ctx(settings, tmp_path):
    return ToolContext(store=RunStore(tmp_path / "run"), data_dir=settings.data_dir)


# -- metrics ---------------------------------------------------------------
def test_query_metric_returns_series_with_source(settings):
    result = query_metric(settings.data_dir, "mrr", months=6)
    assert result["metric"] == "mrr"
    assert result["unit"] == "USD"
    assert len(result["series"]) == 6
    assert result["latest"]["month"] == "2026-11"
    assert result["source"] == "data/monthly_metrics.csv"
    assert "recurring revenue" in result["definition"]


def test_net_mrr_churn_is_churned_over_start_mrr(settings):
    rows = load_rows(settings.data_dir)
    row = rows[-3]
    expected = round(row["churned_mrr"] / row["start_mrr"] * 100, 2)
    result = query_metric(settings.data_dir, "net_mrr_churn", months=3)
    assert result["series"][0]["value"] == expected


def test_runway_uses_trailing_three_month_burn(settings):
    rows = load_rows(settings.data_dir)
    last = rows[-1]
    average_burn = sum(r["burn"] for r in rows[-3:]) / 3
    expected = round(last["cash"] / average_burn, 1)
    assert query_metric(settings.data_dir, "runway", months=3)["latest"]["value"] == expected


def test_unknown_metric_gets_a_hint_listing_valid_ones(settings):
    with pytest.raises(ToolError) as excinfo:
        query_metric(settings.data_dir, "arr")
    assert excinfo.value.code == "unknown_metric"
    assert "net_mrr_churn" in (excinfo.value.hint or "")


@pytest.mark.parametrize("months", [0, 25])
def test_query_metric_rejects_out_of_range_months(settings, months):
    with pytest.raises(ToolError) as excinfo:
        query_metric(settings.data_dir, "mrr", months=months)
    assert excinfo.value.code == "invalid_arguments"


def test_lookup_customer_by_name_and_id(settings):
    by_name = find_customer(settings.data_dir, "acme robotics")
    by_id = find_customer(settings.data_dir, "CUS-1001")
    assert by_name.customer_id == by_id.customer_id == "CUS-1001"
    assert by_name.contact_email.endswith("@acme-robotics.example.com")


def test_lookup_customer_missing_returns_helpful_error(settings):
    with pytest.raises(ToolError) as excinfo:
        find_customer(settings.data_dir, "Globex")
    assert excinfo.value.code == "customer_not_found"
    assert "Acme Robotics" in (excinfo.value.hint or "")


# -- knowledge -------------------------------------------------------------
def test_search_knowledge_finds_the_refund_limit(settings):
    hits = search("refund limits approval", load_chunks(settings.data_dir), k=1)
    assert hits
    score, chunk = hits[0]
    assert chunk.citation == "refund_policy.md#refund-limits"
    assert "$250" in chunk.text


def test_search_knowledge_empty_query(settings):
    with pytest.raises(ToolError):
        search("   ", load_chunks(settings.data_dir))


def test_search_is_deterministic(settings):
    chunks = load_chunks(settings.data_dir)
    first = [(score, chunk.citation) for score, chunk in search("email playbook", chunks, 3)]
    second = [(score, chunk.citation) for score, chunk in search("email playbook", chunks, 3)]
    assert first == second


# -- actions ---------------------------------------------------------------
def test_create_ticket_writes_a_record(ctx):
    record = create_ticket({"title": "Checkout latency", "priority": "P1", "details": "since 09:00"}, ctx)
    assert record["ticket_id"] == "OPS-1001"
    stored = ctx.store.read("tickets.jsonl")
    assert stored[0]["title"] == "Checkout latency"
    assert create_ticket({"title": "Second ticket", "priority": "P3"}, ctx)["ticket_id"] == "OPS-1002"


def test_issue_refund_rejects_amount_above_the_ceiling(ctx):
    with pytest.raises(ToolError) as excinfo:
        issue_refund(
            {
                "customer": "Acme Robotics",
                "amount_usd": REFUND_CEILING_USD + 1,
                "invoice_month": "2026-10",
                "reason": "outage credit requested by the customer",
            },
            ctx,
        )
    assert excinfo.value.code == "policy_ceiling_exceeded"
    assert ctx.store.read("refunds.jsonl") == []


def test_issue_refund_rejects_churned_customer(ctx):
    with pytest.raises(ToolError) as excinfo:
        issue_refund(
            {
                "customer": "Juniper Labs",
                "amount_usd": 50,
                "invoice_month": "2026-10",
                "reason": "service credit for the outage",
            },
            ctx,
        )
    assert excinfo.value.code == "customer_churned"


def test_issue_refund_requires_a_well_formed_invoice_month(ctx):
    with pytest.raises(ToolError) as excinfo:
        issue_refund(
            {
                "customer": "Acme Robotics",
                "amount_usd": 50,
                "invoice_month": "October",
                "reason": "service credit for the outage",
            },
            ctx,
        )
    assert excinfo.value.code == "invalid_invoice_month"


def test_issue_refund_records_and_flags_founder_approval(ctx):
    record = issue_refund(
        {
            "customer": "Acme Robotics",
            "amount_usd": 300,
            "invoice_month": "2026-10",
            "reason": "service credit for the October outage",
        },
        ctx,
    )
    assert record["refund_id"] == "REF-1001"
    assert record["needs_founder_approval"] is True
    assert record["ops_limit_usd"] == REFUND_OPS_LIMIT_USD


def test_send_email_lands_in_the_local_outbox(ctx):
    record = send_email(
        {
            "customer": "Acme Robotics",
            "subject": "Service update: service disruption",
            "body": "Hi Acme Robotics team,\n\n" + "We fixed the queue that caused the delays. " * 3,
        },
        ctx,
    )
    assert record["message_id"] == "MSG-1001"
    assert record["to"] == "billing@acme-robotics.example.com"
    assert "local outbox" in record["delivery"]
    assert len(ctx.store.read("outbox.jsonl")) == 1


def test_draft_email_rejects_a_stub_body(ctx):
    with pytest.raises(ToolError) as excinfo:
        draft_email({"customer": "Acme Robotics", "subject": "Update", "body": "sorry"}, ctx)
    assert excinfo.value.code == "draft_too_short"


def test_draft_email_rejects_unfilled_placeholders(ctx):
    body = "Hi {{customer}},\n\n" + "x" * 100
    with pytest.raises(ToolError) as excinfo:
        draft_email({"customer": "Acme Robotics", "subject": "Update", "body": body}, ctx)
    assert excinfo.value.code == "unfilled_placeholder"


def test_tool_output_is_json_serialisable(ctx):
    record = create_ticket({"title": "Serialise me", "priority": "P2"}, ctx)
    assert json.loads(json.dumps(record))["ticket_id"] == record["ticket_id"]
