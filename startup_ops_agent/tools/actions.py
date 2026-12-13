"""The write tools: tickets, email drafts, sending, refunds.

Two of these are gated. `create_ticket` and `draft_email` stay inside the company and run
without approval. `send_email` leaves the company and `issue_refund` spends money, so the
loop stops before either one and waits for a human. The tools themselves also enforce the
policy ceilings, so an approval cannot talk the agent past the refund limit.
"""
from __future__ import annotations

import re
from datetime import date

from ..errors import ToolError
from .metrics import find_customer
from .registry import ToolContext, ToolSpec

REFUND_OPS_LIMIT_USD = 250
REFUND_CEILING_USD = 2_000
MIN_REASON_CHARS = 10
MIN_BODY_CHARS = 80
_INVOICE_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _today() -> date:  # patched in tests
    return date.today()


def create_ticket(args: dict, ctx: ToolContext) -> dict:
    title = str(args["title"]).strip()
    priority = str(args["priority"])
    details = str(args.get("details", "")).strip()
    ticket_id = ctx.store.next_id("tickets.jsonl", "OPS")
    record = {
        "ticket_id": ticket_id,
        "title": title,
        "priority": priority,
        "details": details,
        "created_on": _today().isoformat(),
    }
    ctx.store.append("tickets.jsonl", record)
    return {"ticket_id": ticket_id, **record}


def draft_email(args: dict, ctx: ToolContext) -> dict:
    customer = find_customer(ctx.data_dir, str(args["customer"]))
    subject = str(args["subject"]).strip()
    body = str(args["body"]).strip()
    if len(body) < MIN_BODY_CHARS:
        raise ToolError(
            "draft_too_short",
            f"The body is {len(body)} characters; a customer email needs at least {MIN_BODY_CHARS}.",
            hint="Say what happened, what we did, and what the customer should do next.",
        )
    if "{{" in body or "}}" in body:
        raise ToolError("unfilled_placeholder", "The draft still contains a template placeholder.")
    draft_id = ctx.store.next_id("drafts.jsonl", "DRF")
    record = {
        "draft_id": draft_id,
        "customer_id": customer.customer_id,
        "customer": customer.name,
        "subject": subject,
        "body": body,
    }
    ctx.store.append("drafts.jsonl", record)
    return {**record, "words": len(body.split())}


def send_email(args: dict, ctx: ToolContext) -> dict:
    customer = find_customer(ctx.data_dir, str(args["customer"]))
    subject = str(args["subject"]).strip()
    body = str(args["body"]).strip()
    if len(body) < MIN_BODY_CHARS:
        raise ToolError(
            "draft_too_short",
            f"The body is {len(body)} characters; a customer email needs at least {MIN_BODY_CHARS}.",
        )
    if "{{" in body or "}}" in body:
        raise ToolError("unfilled_placeholder", "The draft still contains a template placeholder.")
    message_id = ctx.store.next_id("outbox.jsonl", "MSG")
    record = {
        "message_id": message_id,
        "to": customer.contact_email,
        "customer": customer.name,
        "subject": subject,
        "body": body,
        "delivery": "local outbox (no mail provider configured)",
    }
    ctx.store.append("outbox.jsonl", record)
    return record


def issue_refund(args: dict, ctx: ToolContext) -> dict:
    customer = find_customer(ctx.data_dir, str(args["customer"]))
    amount = float(args["amount_usd"])
    invoice_month = str(args["invoice_month"])
    reason = str(args["reason"]).strip()

    if amount <= 0:
        raise ToolError("invalid_amount", "A refund has to be more than $0.")
    if amount > REFUND_CEILING_USD:
        raise ToolError(
            "policy_ceiling_exceeded",
            (
                f"${amount:,.0f} is above the ${REFUND_CEILING_USD:,} ceiling in the refund policy. "
                "Refunds above the ceiling are not offered at all."
            ),
            hint="Offer a service credit for the affected months instead, and tell the requester why.",
        )
    if customer.status != "active":
        raise ToolError(
            "customer_churned",
            f"{customer.name} is {customer.status}; churned accounts go to finance, not ops.",
        )
    if not _INVOICE_MONTH.match(invoice_month):
        raise ToolError(
            "invalid_invoice_month",
            f"invoice_month must look like 2026-10, got {invoice_month!r}.",
        )
    if len(reason) < MIN_REASON_CHARS:
        raise ToolError(
            "reason_too_short",
            f"The reason needs at least {MIN_REASON_CHARS} characters so finance can audit it.",
        )

    refund_id = ctx.store.next_id("refunds.jsonl", "REF")
    record = {
        "refund_id": refund_id,
        "customer_id": customer.customer_id,
        "customer": customer.name,
        "amount_usd": amount,
        "invoice_month": invoice_month,
        "reason": reason,
        "status": "recorded",
        "ops_limit_usd": REFUND_OPS_LIMIT_USD,
        "needs_founder_approval": amount > REFUND_OPS_LIMIT_USD,
    }
    ctx.store.append("refunds.jsonl", record)
    return record


def build_action_tools(ctx: ToolContext) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="create_ticket",
            description=(
                "File an internal operations ticket. Use the incident severity for priority. "
                "Stays inside the company, no approval needed."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "minLength": 6, "example": "Checkout latency above 5s"},
                    "priority": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
                    "details": {
                        "type": "string",
                        "example": "Who is affected, when it started, what has been tried.",
                    },
                },
                "required": ["title", "priority"],
                "additionalProperties": False,
            },
            risk="write_internal",
            handler=create_ticket,
        ),
        ToolSpec(
            name="draft_email",
            description=(
                "Write a customer email draft and store it. Drafting is safe; sending is a "
                "separate, gated tool. Follow the customer email playbook."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "customer": {"type": "string", "minLength": 2, "example": "Acme Robotics"},
                    "subject": {"type": "string", "minLength": 4},
                    "body": {"type": "string", "minLength": MIN_BODY_CHARS},
                },
                "required": ["customer", "subject", "body"],
                "additionalProperties": False,
            },
            risk="write_internal",
            handler=draft_email,
        ),
        ToolSpec(
            name="send_email",
            description=(
                "Send an email to a customer's billing contact. This leaves the company, so "
                "the runtime pauses for human approval before it runs."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "customer": {"type": "string", "minLength": 2},
                    "subject": {"type": "string", "minLength": 4},
                    "body": {"type": "string", "minLength": MIN_BODY_CHARS},
                },
                "required": ["customer", "subject", "body"],
                "additionalProperties": False,
            },
            risk="external",
            handler=send_email,
        ),
        ToolSpec(
            name="issue_refund",
            description=(
                "Record a refund against a customer's invoice. Spends money, so the runtime "
                "pauses for human approval. The tool enforces the policy ceilings itself."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "customer": {"type": "string", "minLength": 2},
                    "amount_usd": {"type": "number", "minimum": 1, "maximum": 100000},
                    "invoice_month": {"type": "string", "minLength": 7, "example": "2026-10"},
                    "reason": {"type": "string", "minLength": MIN_REASON_CHARS},
                },
                "required": ["customer", "amount_usd", "invoice_month", "reason"],
                "additionalProperties": False,
            },
            risk="money",
            handler=issue_refund,
        ),
    ]
