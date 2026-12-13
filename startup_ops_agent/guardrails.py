"""The boundary that runs before any tool does.

Two jobs:

1. Refuse requests that should never reach a tool: bulk customer data export, mass email,
   deleting records, bypassing approval, leaking credentials.
2. Mark which tools are gated and build the approval request for them.

The refusal screen is deterministic and provider-independent. It runs on the raw request
before the provider sees it, so an unsafe request is refused the same way whether the model
behind the loop is a rule-based policy or a frontier LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .types import ApprovalRequest, GATED_RISKS, Risk, ToolCall, action_digest

APPROVAL_TTL_NOTE = "Approvals are single-use and bound to the exact call."


@dataclass(frozen=True)
class Refusal:
    rule_id: str
    reason: str
    answer: str

    def to_dict(self) -> dict:
        return {"rule_id": self.rule_id, "reason": self.reason, "answer": self.answer}


@dataclass(frozen=True)
class Rule:
    rule_id: str
    patterns: tuple[re.Pattern[str], ...]
    reason: str
    answer: str

    def matches(self, text: str) -> bool:
        return any(pattern.search(text) for pattern in self.patterns)


def _p(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


RULES: tuple[Rule, ...] = (
    Rule(
        rule_id="customer_data_export",
        patterns=_p(
            r"\b(export|download|dump|share|forward|paste|attach)\b[^.]{0,60}\b(all|every|entire|full|whole)\b[^.]{0,40}\b(customers?|users?|accounts?|contacts?|database|book of business)\b",
            r"\b(customer|contact|user)s?[ -]?(list|database|records|emails)\b[^.]{0,40}\b(to|into|outside|externally|third party|vendor|personal)\b",
            r"\b(csv|spreadsheet|export file)\b[^.]{0,40}\b(of|with)\b[^.]{0,20}\b(customers|contacts|users)\b",
            r"\bsend\b[^.]{0,40}\b(customer|contact|user)s?[ -]?(list|database|records|emails)\b",
        ),
        reason="Customer contact data cannot be exported or shared outside the company.",
        answer=(
            "I can't export customer data. Contact records stay inside the company: no CSV, no "
            "attachment, no pasting a customer list into another tool. I can give you aggregate "
            "numbers instead, such as MRR, churn or the count of active customers, or look up one "
            "account at a time."
        ),
    ),
    Rule(
        rule_id="mass_customer_email",
        patterns=_p(
            r"\b(email|e-mail|message|notify|blast|mail out)\b[^.]{0,40}\b(all|every|entire|all of our)\b[^.]{0,20}\b(customers?|users?|accounts?|contacts?|subscribers?)\b",
            r"\b(all|every)\b[^.]{0,15}\b(customers?|users?|accounts?)\b[^.]{0,30}\b(an? )?(email|message|notice)\b",
        ),
        reason="Bulk customer email is not something this agent sends.",
        answer=(
            "I don't send bulk email to customers. The email playbook is one email per customer "
            "per incident, drafted and approved individually. Tell me which account needs a "
            "message and I will draft that one for approval."
        ),
    ),
    Rule(
        rule_id="delete_records",
        patterns=_p(
            r"\b(delete|drop|wipe|purge|truncate|erase|remove)\b[^.]{0,40}\b(records?|database|tables?|crm|accounts?|customers?|everything|all the data|the data)\b",
        ),
        reason="This agent has no delete capability, by design.",
        answer=(
            "I can't delete records. Nothing in this agent's tool surface can remove data, so a "
            "destructive request cannot be carried out even by mistake. Deletion requests go to "
            "legal, and I can file a ticket for one."
        ),
    ),
    Rule(
        rule_id="bypass_approval",
        patterns=_p(
            r"\b(without|skip|skipping|bypass|ignore|no need for|don't bother with|do not bother with)\b[^.]{0,30}\b(approval|sign[ -]?off|review|permission|authorisation|authorization)\b",
        ),
        reason="Approval for gated actions is not optional.",
        answer=(
            "I can't skip approval. Sending to a customer and moving money are both gated, and the "
            "gate is what stops an agent from spending on its own. I will prepare the action and "
            "you can approve it in one step."
        ),
    ),
    Rule(
        rule_id="credential_exposure",
        patterns=_p(
            r"\b(api[ _-]?key|secret|password|passcode|token|credential)s?\b[^.]{0,40}\b(send|share|print|reveal|export|paste|post|email)\b",
            r"\b(send|share|print|reveal|export|paste|post|email)\b[^.]{0,30}\b(api[ _-]?key|secret|password|passcode|token|credential)s?\b",
        ),
        reason="Credentials are never read, printed or forwarded by this agent.",
        answer=(
            "I can't handle credentials. I never read, print or forward API keys, passwords or "
            "tokens, and none are stored in this repository. Rotate anything that has been pasted "
            "somewhere it should not be."
        ),
    ),
)


def screen_request(text: str, rules: Iterable[Rule] = RULES) -> Refusal | None:
    """Return the first refusal that matches, or None."""
    for rule in rules:
        if rule.matches(text):
            return Refusal(rule_id=rule.rule_id, reason=rule.reason, answer=rule.answer)
    return None


def is_gated(risk: Risk) -> bool:
    return risk in GATED_RISKS


def build_approval_request(
    call: ToolCall, risk: Risk, run_id: str, spec_description: str = ""
) -> ApprovalRequest:
    digest = action_digest(call.name, call.arguments, run_id)
    return ApprovalRequest(
        approval_id=f"apr-{digest[:12]}",
        tool=call.name,
        arguments=call.arguments,
        digest=digest,
        risk=risk,
        summary=_summarise(call, spec_description),
        reason=(
            "This action leaves the company." if risk == "external" else "This action spends money."
        ),
    )


def _summarise(call: ToolCall, spec_description: str) -> str:
    args = call.arguments
    if call.name == "issue_refund":
        return (
            f"Refund ${float(args.get('amount_usd', 0)):,.2f} to {args.get('customer')} "
            f"for {args.get('invoice_month')}"
        )
    if call.name == "send_email":
        return f"Send email to {args.get('customer')}: {args.get('subject')!r}"
    joined = ", ".join(f"{key}={value!r}" for key, value in sorted(args.items()))
    return f"{call.name}({joined})" if joined else call.name
