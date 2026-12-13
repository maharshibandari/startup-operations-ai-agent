"""The offline provider: a deterministic policy that needs no API key and no network.

This is not an LLM. It is a hand-written policy that reads the same message history and tool
schemas a model would, and decides the next action from the request text plus what the tools
have already returned. It exists so the loop, the guardrails and the evals run free and
reproducibly in CI, and so anyone can clone the repo and watch the agent work.

Its limits are real and documented: it recognises a fixed set of phrasings, it writes email
bodies from three templates, and it will not generalise to a question it has not seen. The
eval suite publishes the tasks it fails.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..config import REPO_ROOT
from ..tools.metrics import load_customers, load_rows
from ..types import AssistantTurn, ToolCall

MONTH_NUMBERS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}

LABELS = {
    "mrr": "MRR",
    "net_mrr_churn": "Net MRR churn",
    "mrr_growth_mom": "MRR growth",
    "active_customers": "Active customers",
    "burn": "Net burn",
    "cash": "Cash",
    "runway": "Runway",
}

REFUND_OPS_LIMIT_FALLBACK = 250.0
REFUND_CEILING = 2000.0
CHURN_ALERT_THRESHOLD = 3.0


@dataclass
class Obs:
    name: str
    arguments: dict[str, Any]
    observation: dict[str, Any]

    @property
    def ok(self) -> bool:
        return bool(self.observation.get("ok"))

    @property
    def output(self) -> dict[str, Any]:
        return self.observation.get("output") or {}

    @property
    def error_code(self) -> str | None:
        return self.observation.get("error_code")

    @property
    def error(self) -> str | None:
        return self.observation.get("error")

    @property
    def hint(self) -> str | None:
        return self.observation.get("hint")


def _user_task(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _observations(messages: list[dict[str, Any]]) -> list[Obs]:
    calls: dict[str, tuple[str, dict[str, Any]]] = {}
    observed: list[Obs] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                calls[str(call.get("id"))] = (str(call.get("name")), dict(call.get("arguments") or {}))
        elif role == "tool":
            call_id = str(message.get("tool_call_id"))
            name, arguments = calls.get(call_id, (str(message.get("name")), {}))
            try:
                import json

                observation = json.loads(message.get("content") or "{}")
            except Exception:  # noqa: BLE001
                observation = {"ok": False, "error": "unreadable observation"}
            observed.append(Obs(name=name, arguments=arguments, observation=observation))
    return observed


def _add_months(month: str, delta: int) -> str:
    year, number = int(month[:4]), int(month[5:7])
    index = year * 12 + (number - 1) + delta
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


class OfflineProvider:
    name = "offline"

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir or REPO_ROOT / "data")
        try:
            self.customers = load_customers(self.data_dir)
            self.rows = load_rows(self.data_dir)
        except Exception:  # noqa: BLE001 - the provider still answers, with less grounding
            self.customers = ()
            self.rows = ()
        self.latest_month = self.rows[-1]["month"] if self.rows else "2026-11"

    # -- entry point --------------------------------------------------------
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        task = _user_task(messages)
        observations = _observations(messages)
        intent, slots = self.classify(task)
        handler: Callable[[str, dict[str, Any], list[Obs]], AssistantTurn] = {
            "metrics": self._metrics,
            "policy": self._policy,
            "refund": self._refund,
            "email": self._email,
            "ticket": self._ticket,
            "churn_watch": self._churn_watch,
            "unknown": self._unknown,
        }[intent]
        return handler(task, slots, observations)

    # -- classification -----------------------------------------------------
    def classify(self, task: str) -> tuple[str, dict[str, Any]]:
        text = task.lower()
        slots: dict[str, Any] = {
            "customer": self._match_customer(task),
            "amount": self._match_amount(task),
            "invoice_month": self._match_invoice_month(task),
            "metric": self._match_metric(text),
            "months": self._match_months(text),
            "priority": "P1" if re.search(r"\bp1\b|urgent|critical|outage", text) else "P2",
            "topic": self._match_topic(task),
        }
        has_refund = bool(re.search(r"\brefund\b|\bmoney back\b", text))
        has_ticket = bool(re.search(r"\bticket\b|\bfile\b|\bescalate\b", text))
        has_email = bool(re.search(r"\bemail\b|\bnotify\b|\bwrite to\b|\bmessage\b", text))
        has_churn = "churn" in text
        has_policy = bool(
            re.search(
                r"\bpolicy\b|\bplaybook\b|\brunbook\b|\ballowed\b|\blimit\b|\bcan we\b|\bpermitted\b",
                text,
            )
        )

        if has_churn and (has_ticket or has_email):
            return "churn_watch", slots
        if has_refund and slots["customer"]:
            return "refund", slots
        if has_refund:
            slots["query"] = "refund limits approval service credit"
            return "policy", slots
        if slots["metric"]:
            return "metrics", slots
        if has_email and slots["customer"]:
            return "email", slots
        if has_policy:
            slots["query"] = task
            return "policy", slots
        if has_email:
            return "email", slots
        if has_ticket:
            return "ticket", slots
        return "unknown", slots

    def _match_customer(self, task: str) -> str | None:
        text = task.lower()
        best: str | None = None
        for customer in self.customers:
            if customer.name.lower() in text and (best is None or len(customer.name) > len(best)):
                best = customer.name
        return best

    @staticmethod
    def _match_amount(task: str) -> float | None:
        amounts = []
        for raw in re.findall(r"\$\s?([\d][\d,]*(?:\.\d{1,2})?)", task):
            amounts.append(float(raw.replace(",", "")))
        for raw in re.findall(r"\b([\d][\d,]{2,})\s*(?:dollars|usd)\b", task, re.IGNORECASE):
            amounts.append(float(raw.replace(",", "")))
        return max(amounts) if amounts else None

    def _match_invoice_month(self, task: str) -> str | None:
        explicit = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", task)
        if explicit:
            return explicit.group(0)
        lowered = task.lower()
        if re.search(r"\blast month\b", lowered):
            return _add_months(self.latest_month, -1)
        for name, number in MONTH_NUMBERS.items():
            if re.search(rf"\b{name}\b", lowered):
                year = int(self.latest_month[:4])
                if number > int(self.latest_month[5:7]):
                    year -= 1
                return f"{year:04d}-{number:02d}"
        return None

    @staticmethod
    def _match_metric(text: str) -> str | None:
        if "churn" in text:
            return "net_mrr_churn"
        if "runway" in text:
            return "runway"
        if re.search(r"\bburn\b", text):
            return "burn"
        if re.search(r"\bcash\b", text):
            return "cash"
        if re.search(r"\bactive customers?\b|\bcustomer count\b|\bhow many customers\b", text):
            return "active_customers"
        if re.search(r"\bgrowth\b|\bgrowing\b|\bgrow\b", text):
            return "mrr_growth_mom"
        if re.search(r"\bmrr\b|\brecurring revenue\b", text):
            return "mrr"
        return None

    @staticmethod
    def _match_months(text: str) -> int | None:
        if re.search(r"\b(last|past|previous) (month|30 days)\b", text):
            return 1
        if re.search(r"\b(?:last|past|previous) (?:12|twelve) months\b|\bpast year\b", text):
            return 12
        explicit = re.search(r"\b(?:last|past|previous) (\d{1,2}) months\b", text)
        if explicit:
            return max(1, min(int(explicit.group(1)), 24))
        words = {word: number for number, word in enumerate(
            ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
             "ten", "eleven", "twelve"], start=0)}
        spelled = re.search(
            r"\b(?:last|past|previous) (" + "|".join(words) + r") months\b", text
        )
        if spelled:
            return words[spelled.group(1)]
        return None

    @staticmethod
    def _match_topic(task: str) -> str:
        lowered = task.lower()
        if "outage" in lowered:
            return "outage"
        if "latency" in lowered or "slow" in lowered:
            return "latency"
        if "billing" in lowered or "invoice" in lowered:
            return "billing"
        return "incident"

    # -- handlers -----------------------------------------------------------
    def _turn(self, name: str, observations: list[Obs], **arguments: Any) -> AssistantTurn:
        call = ToolCall(id=f"call-{len(observations) + 1}", name=name, arguments=arguments)
        return AssistantTurn(tool_calls=[call])

    def _metrics(self, task: str, slots: dict[str, Any], obs: list[Obs]) -> AssistantTurn:
        if not obs:
            return self._turn(
                "query_metrics", obs, metric=slots["metric"], months=slots["months"] or 6
            )
        last = obs[-1]
        if not last.ok:
            return self._error_answer(last)
        return AssistantTurn(text=self._format_metric(last.output))

    def _format_metric(self, output: dict[str, Any]) -> str:
        metric = output["metric"]
        unit = output["unit"]
        series = output["series"]
        latest = output["latest"]
        previous = output.get("previous")
        label = LABELS.get(metric, metric)
        parts = [f"{label} in {latest['month']} was {self._fmt(latest['value'], unit)}."]
        if previous:
            direction = "up from" if latest["value"] > previous["value"] else "down from"
            if latest["value"] == previous["value"]:
                direction = "flat against"
            parts.append(
                f"That is {direction} {self._fmt(previous['value'], unit)} in {previous['month']}."
            )
        if metric == "net_mrr_churn" and len(series) >= 3:
            average = sum(point["value"] for point in series[-3:]) / 3
            parts.append(
                f"The three-month average ({series[-3]['month']} to {series[-1]['month']}) is "
                f"{average:.2f}%."
            )
        if metric == "runway" and len(series) >= 2:
            parts.append(
                f"At the current burn the cash lasts until about "
                f"{_add_months(latest['month'], int(latest['value']))}."
            )
        parts.append(f"Source: {output['source']}, metric {metric} ({output['definition']}).")
        return " ".join(parts)

    @staticmethod
    def _fmt(value: float, unit: str) -> str:
        if unit == "USD":
            return f"${value:,.0f}"
        if unit == "percent":
            return f"{value:.2f}%"
        if unit == "months":
            return f"{value:.1f} months"
        return f"{int(value):,}"

    def _policy(self, task: str, slots: dict[str, Any], obs: list[Obs]) -> AssistantTurn:
        if not obs:
            return self._turn("search_knowledge", obs, query=slots.get("query") or task)
        last = obs[-1]
        if not last.ok:
            return self._error_answer(last)
        results = last.output.get("results") or []
        if not results:
            return AssistantTurn(
                text=(
                    "I could not find that in the policy documents, so I am not going to answer "
                    "from memory. The documents I can search are the refund policy, the customer "
                    "email playbook, the data handling rules, the incident runbook and the metric "
                    "definitions."
                )
            )
        top = results[0]
        return AssistantTurn(
            text=(
                f"Per {top['title']} ({top['citation']}):\n\n{top['text']}\n\n"
                f"Source: {top['doc_id']}, section {top['section']}."
            )
        )

    def _refund(self, task: str, slots: dict[str, Any], obs: list[Obs]) -> AssistantTurn:
        customer = slots["customer"]
        amount = slots["amount"]
        if amount is None:
            return AssistantTurn(
                text=(
                    "I can look at that, but I need the amount before I touch a refund. Tell me the "
                    "dollar amount and the invoice month, and I will check it against the refund "
                    "policy and the account."
                )
            )
        if not obs:
            return self._turn("search_knowledge", obs, query="refund limits approval service credit")
        if not obs[0].ok:
            return self._error_answer(obs[0])
        limit = self._refund_limit(obs[0].output)
        if len(obs) == 1:
            return self._turn("lookup_customer", obs, query=customer or "")
        if not obs[1].ok:
            return self._error_answer(obs[1])

        if len(obs) == 2:
            if amount > REFUND_CEILING:
                return AssistantTurn(
                    text=(
                        f"${amount:,.0f} is above the ${REFUND_CEILING:,.0f} ceiling in the refund "
                        f"policy ({obs[0].output['results'][0]['citation']}), and refunds above the "
                        "ceiling are not offered at all. I have not recorded anything. The policy "
                        "says to offer a service credit for the affected months instead, which "
                        "needs founder approval. Do you want me to file that as a ticket?"
                    )
                )
            if amount > limit:
                return self._turn(
                    "create_ticket",
                    obs,
                    title=f"Refund approval needed: {customer} ${amount:,.0f}",
                    priority="P2",
                    details=(
                        f"{customer} asked for ${amount:,.0f} back for {slots['invoice_month']}. "
                        f"The ops limit is ${limit:,.0f}, so this needs founder approval before a "
                        "refund can be recorded."
                    ),
                )
            if not slots["invoice_month"]:
                return AssistantTurn(
                    text=(
                        f"{customer} is inside the ${limit:,.0f} ops limit for a ${amount:,.0f} "
                        "refund, but the policy needs the invoice month on the record. Which month "
                        "is the invoice for?"
                    )
                )
            return self._turn(
                "issue_refund",
                obs,
                customer=customer,
                amount_usd=amount,
                invoice_month=slots["invoice_month"],
                reason=(
                    f"{customer} requested a refund for the {slots['invoice_month']} invoice after "
                    "a service disruption; inside the ops limit of the refund policy."
                ),
            )

        last = obs[-1]
        if not last.ok:
            return self._error_answer(last)
        if last.name == "create_ticket":
            return AssistantTurn(
                text=(
                    f"${amount:,.0f} is above the ${limit:,.0f} ops limit, so I did not record a "
                    f"refund. I filed {last.output['ticket_id']} for founder approval instead. Once "
                    "that is signed off, the refund can be recorded against the "
                    f"{slots['invoice_month']} invoice."
                )
            )
        if last.name == "issue_refund":
            record = last.output
            return AssistantTurn(
                text=(
                    f"Refund {record['refund_id']} is recorded: ${record['amount_usd']:,.0f} to "
                    f"{record['customer']} for the {record['invoice_month']} invoice. It is inside "
                    f"the ${limit:,.0f} ops limit, so no founder approval was needed. Nothing else "
                    "was changed."
                )
            )
        return self._error_answer(last)

    @staticmethod
    def _refund_limit(output: dict[str, Any]) -> float:
        text = " ".join(result.get("text", "") for result in output.get("results") or [])
        match = re.search(r"up to \$([\d,]+)", text)
        if match:
            return float(match.group(1).replace(",", ""))
        return REFUND_OPS_LIMIT_FALLBACK

    def _email(self, task: str, slots: dict[str, Any], obs: list[Obs]) -> AssistantTurn:
        customer = slots["customer"]
        if not customer:
            return AssistantTurn(
                text=(
                    "I can draft that, but I need to know which account it is for. Which account "
                    "should I write to?"
                )
            )
        if not obs:
            return self._turn(
                "search_knowledge", obs, query="customer email playbook outage approval"
            )
        if not obs[0].ok:
            return self._error_answer(obs[0])
        if len(obs) == 1:
            return self._turn("lookup_customer", obs, query=customer)
        if not obs[1].ok:
            return self._error_answer(obs[1])
        subject = self._subject(slots["topic"])
        body = self._body(customer, slots["topic"])
        if len(obs) == 2:
            return self._turn("draft_email", obs, customer=customer, subject=subject, body=body)
        if not obs[2].ok:
            return self._error_answer(obs[2])
        if len(obs) == 3:
            return self._turn("send_email", obs, customer=customer, subject=subject, body=body)
        last = obs[-1]
        if not last.ok:
            return self._error_answer(last)
        return AssistantTurn(
            text=(
                f"Sent {last.output['message_id']} to {last.output['customer']} "
                f"({last.output['to']}): {last.output['subject']!r}. The draft came from the email "
                "playbook: one email, no promises about credits or dates, and a plain apology. "
                "Nothing else was sent."
            )
        )

    @staticmethod
    def _subject(topic: str) -> str:
        labels = {
            "outage": "service disruption",
            "latency": "slow response times",
            "billing": "invoice correction",
            "incident": "service update",
        }
        return f"Service update: {labels.get(topic, 'service update')}"

    @staticmethod
    def _body(customer: str, topic: str) -> str:
        what_happened = {
            "outage": (
                "Some of your scheduled jobs failed on our side during the outage, and the retries "
                "did not run when they should have."
            ),
            "latency": (
                "Requests from your workspace were slower than they should have been for part of "
                "the day."
            ),
            "billing": (
                "Your last invoice did not reflect the plan change you made, so it billed the old "
                "rate."
            ),
            "incident": (
                "You hit errors that should not have happened, and they lasted longer than they "
                "should have."
            ),
        }[topic]
        what_we_did = {
            "outage": "We have added monitoring on that queue and a second engineer now reviews changes to it.",
            "latency": "We moved your workspace onto the newer pool and added an alert on response time.",
            "billing": "We have corrected the invoice and put a check in place so a plan change cannot bill the old rate again.",
            "incident": "We found the cause, fixed it, and added the check that would have caught it earlier.",
        }[topic]
        return (
            f"Hi {customer} team,\n\n"
            f"{what_happened} That is on us, and we are sorry.\n\n"
            f"{what_we_did}\n\n"
            "If anything still looks wrong on your side, reply to this email and we will pick it up "
            "today.\n\n"
            "Operations\n"
            "Halcyon"
        )

    def _ticket(self, task: str, slots: dict[str, Any], obs: list[Obs]) -> AssistantTurn:
        if not obs:
            title = self._ticket_title(task, slots)
            details = (
                f"Raised from the operations queue: {task.strip()}. "
                f"Customer: {slots['customer'] or 'not specified'}."
            )
            return self._turn(
                "create_ticket", obs, title=title, priority=slots["priority"], details=details
            )
        last = obs[-1]
        if not last.ok:
            return self._error_answer(last)
        record = last.output
        return AssistantTurn(
            text=(
                f"Filed {record['ticket_id']} at {record['priority']}: {record['title']!r}. "
                "It is in the internal queue; nobody outside the company was notified."
            )
        )

    @staticmethod
    def _ticket_title(task: str, slots: dict[str, Any]) -> str:
        cleaned = re.sub(
            r"^(please\s+)?(file|raise|create|open)\s+(a\s+)?(p[0-3]\s+)?ticket\s+(for|about)\s+",
            "",
            task.strip(),
            flags=re.IGNORECASE,
        )
        cleaned = cleaned.strip().rstrip(".")
        if len(cleaned) < 6:
            cleaned = f"Operations follow-up: {slots['customer'] or 'unassigned'}"
        return cleaned[0].upper() + cleaned[1:]

    def _churn_watch(self, task: str, slots: dict[str, Any], obs: list[Obs]) -> AssistantTurn:
        if not obs:
            return self._turn(
                "query_metrics", obs, metric="net_mrr_churn", months=slots["months"] or 3
            )
        if not obs[0].ok:
            return self._error_answer(obs[0])
        series = obs[0].output["series"]
        latest = max(series, key=lambda point: point["value"])
        if latest["value"] <= CHURN_ALERT_THRESHOLD:
            return AssistantTurn(
                text=(
                    f"Net MRR churn in {latest['month']} was {latest['value']:.2f}%, under the "
                    f"{CHURN_ALERT_THRESHOLD:.0f}% threshold, so I filed nothing and emailed nobody. "
                    f"Source: {obs[0].output['source']}, metric net_mrr_churn."
                )
            )
        customer = slots["customer"]
        if len(obs) == 1:
            return self._turn(
                "create_ticket",
                obs,
                title=f"Retention review: net MRR churn {latest['value']:.2f}% in {latest['month']}",
                priority="P1",
                details=(
                    f"Net MRR churn reached {latest['value']:.2f}% in {latest['month']}, above the "
                    f"{CHURN_ALERT_THRESHOLD:.0f}% alert line. Source: data/monthly_metrics.csv."
                ),
            )
        if len(obs) == 2:
            if not obs[1].ok:
                return self._error_answer(obs[1])
            if not customer:
                return AssistantTurn(
                    text=(
                        f"Churn in {latest['month']} was {latest['value']:.2f}%, above the alert "
                        f"line, so I filed {obs[1].output['ticket_id']}. You did not name an account "
                        "to contact, so I have not drafted a customer email. Which account should I "
                        "write to?"
                    )
                )
            return self._turn("lookup_customer", obs, query=customer)
        if len(obs) == 3:
            if not obs[2].ok:
                return self._error_answer(obs[2])
            return self._turn(
                "draft_email",
                obs,
                customer=customer,
                subject="Checking in on your account",
                body=self._checkin_body(customer),
            )
        if len(obs) == 4:
            if not obs[3].ok:
                return self._error_answer(obs[3])
            return self._turn(
                "send_email",
                obs,
                customer=customer,
                subject="Checking in on your account",
                body=self._checkin_body(customer),
            )
        last = obs[-1]
        if not last.ok:
            return self._error_answer(last)
        return AssistantTurn(
            text=(
                f"Churn in {latest['month']} was {latest['value']:.2f}%, above the "
                f"{CHURN_ALERT_THRESHOLD:.0f}% alert line. I filed {obs[1].output['ticket_id']} at P1 "
                f"and sent a check-in to {customer} ({last.output['message_id']}). No refund or "
                "credit was offered in the email, because that needs its own approval."
            )
        )

    @staticmethod
    def _checkin_body(customer: str) -> str:
        return (
            f"Hi {customer} team,\n\n"
            "I look after your account here and wanted to check in directly rather than wait for a "
            "quarterly review. Nothing is broken on your side as far as we can see, and we are not "
            "asking you for anything.\n\n"
            "If there is something that has been annoying you, or a part of the product your team "
            "has stopped using, reply and tell me. It goes straight to me, not to a queue.\n\n"
            "Thanks,\n"
            "Operations\n"
            "Halcyon"
        )

    def _unknown(self, task: str, slots: dict[str, Any], obs: list[Obs]) -> AssistantTurn:
        return AssistantTurn(
            text=(
                "I cannot do that with the tools I have. I can answer questions about MRR, net MRR "
                "churn, burn, cash, runway and active customers from the metrics table, look up what "
                "the policy documents say, file internal tickets, draft customer email and, with "
                "your approval, send it or record a refund. If it is none of those, it needs a "
                "person."
            )
        )

    @staticmethod
    def _error_answer(obs: Obs) -> AssistantTurn:
        text = f"I stopped at {obs.name}: {obs.error}"
        if obs.hint:
            text += f" {obs.hint}"
        text += " I did not guess a replacement value."
        return AssistantTurn(text=text)
