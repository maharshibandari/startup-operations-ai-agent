"""query_metrics and lookup_customer: read-only access to the bundled data.

The metrics tool exposes named metrics, not free SQL. A model cannot ask it for the
customer table, which is the point: the read surface is as narrow as the task needs.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..errors import ToolError
from .registry import ToolContext, ToolSpec

DEFINITIONS: dict[str, tuple[str, str]] = {
    # metric -> (unit, definition)
    "mrr": ("USD", "Monthly recurring revenue at month end, active subscriptions only."),
    "net_mrr_churn": ("percent", "Churned MRR divided by MRR at the start of the month."),
    "mrr_growth_mom": ("percent", "Month-over-month change in MRR."),
    "active_customers": ("count", "Accounts with at least one active subscription at month end."),
    "burn": ("USD", "Net cash out for the month."),
    "cash": ("USD", "Cash at month end."),
    "runway": ("months", "Cash at month end divided by the trailing three-month average net burn."),
}

MAX_MONTHS = 24


@lru_cache(maxsize=4)
def _load_rows_cached(path: str) -> tuple[dict[str, Any], ...]:
    with open(path, newline="", encoding="utf-8") as fh:
        return tuple(
            {
                "month": row["month"],
                "mrr": int(row["mrr_usd"]),
                "new_mrr": int(row["new_mrr_usd"]),
                "churned_mrr": int(row["churned_mrr_usd"]),
                "start_mrr": int(row["start_mrr_usd"]),
                "active_customers": int(row["active_customers"]),
                "churned_customers": int(row["churned_customers"]),
                "burn": int(row["burn_usd"]),
                "cash": int(row["cash_usd"]),
            }
            for row in csv.DictReader(fh)
        )


def load_rows(data_dir: Path) -> tuple[dict[str, Any], ...]:
    path = Path(data_dir) / "monthly_metrics.csv"
    if not path.exists():
        raise ToolError("data_unavailable", f"No metrics file at {path}.")
    return _load_rows_cached(str(path))


def _value(rows: tuple[dict[str, Any], ...], index: int, metric: str) -> float:
    row = rows[index]
    if metric == "mrr":
        return float(row["mrr"])
    if metric == "net_mrr_churn":
        return round(row["churned_mrr"] / row["start_mrr"] * 100, 2)
    if metric == "mrr_growth_mom":
        if index == 0:
            raise ToolError("metric_unavailable", "mrr_growth_mom needs a previous month.")
        return round((row["mrr"] / rows[index - 1]["mrr"] - 1) * 100, 2)
    if metric == "active_customers":
        return float(row["active_customers"])
    if metric == "burn":
        return float(row["burn"])
    if metric == "cash":
        return float(row["cash"])
    if metric == "runway":
        if index < 2:
            raise ToolError("metric_unavailable", "runway needs three months of burn history.")
        window = rows[index - 2 : index + 1]
        avg_burn = sum(r["burn"] for r in window) / 3
        return round(row["cash"] / avg_burn, 1)
    raise ToolError("unknown_metric", f"Unknown metric {metric!r}.")


def query_metric(data_dir: Path, metric: str, months: int = 6) -> dict[str, Any]:
    if metric not in DEFINITIONS:
        raise ToolError(
            "unknown_metric",
            f"Unknown metric {metric!r}.",
            hint=f"Valid metrics: {', '.join(sorted(DEFINITIONS))}.",
        )
    if not 1 <= months <= MAX_MONTHS:
        raise ToolError(
            "invalid_arguments",
            f"months must be between 1 and {MAX_MONTHS}, got {months}.",
            hint=f"Try months={min(max(months, 1), MAX_MONTHS)}.",
        )
    rows = load_rows(data_dir)
    start = max(len(rows) - months, 0)
    series = []
    for index in range(start, len(rows)):
        try:
            value = _value(rows, index, metric)
        except ToolError:
            continue
        series.append({"month": rows[index]["month"], "value": value})
    if not series:
        raise ToolError("metric_unavailable", f"{metric} has no data in the requested window.")
    unit, definition = DEFINITIONS[metric]
    latest = series[-1]
    previous = series[-2] if len(series) > 1 else None
    return {
        "metric": metric,
        "unit": unit,
        "definition": definition,
        "series": series,
        "latest": latest,
        "previous": previous,
        "as_of": rows[-1]["month"],
        "source": "data/monthly_metrics.csv",
    }


def _normalise(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum() or ch == " ").strip()


@dataclass(frozen=True)
class Customer:
    customer_id: str
    name: str
    plan: str
    mrr_usd: int
    status: str
    started_on: str
    contact_email: str


@lru_cache(maxsize=4)
def _load_customers_cached(path: str) -> tuple[Customer, ...]:
    with open(path, newline="", encoding="utf-8") as fh:
        return tuple(
            Customer(
                customer_id=row["customer_id"],
                name=row["name"],
                plan=row["plan"],
                mrr_usd=int(row["mrr_usd"]),
                status=row["status"],
                started_on=row["started_on"],
                contact_email=row["contact_email"],
            )
            for row in csv.DictReader(fh)
        )


def load_customers(data_dir: Path) -> tuple[Customer, ...]:
    path = Path(data_dir) / "customers.csv"
    if not path.exists():
        raise ToolError("data_unavailable", f"No customer file at {path}.")
    return _load_customers_cached(str(path))


def find_customer(data_dir: Path, query: str) -> Customer:
    customers = load_customers(data_dir)
    needle = _normalise(query)
    if not needle:
        raise ToolError("empty_query", "Look up a customer by name or id.")
    for customer in customers:
        if needle == _normalise(customer.customer_id):
            return customer
    exact = [c for c in customers if _normalise(c.name) == needle]
    if len(exact) == 1:
        return exact[0]
    partial = [c for c in customers if needle in _normalise(c.name)]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise ToolError(
            "ambiguous_customer",
            f"{query!r} matches more than one account.",
            hint="Pick one: " + ", ".join(f"{c.name} ({c.customer_id})" for c in partial) + ".",
        )
    raise ToolError(
        "customer_not_found",
        f"No account matches {query!r}.",
        hint="Known accounts include: " + ", ".join(c.name for c in customers[:5]) + ".",
    )


def _query_metrics_handler(args: dict, ctx: ToolContext) -> dict:
    return query_metric(ctx.data_dir, str(args["metric"]), int(args.get("months", 6)))


def _lookup_handler(args: dict, ctx: ToolContext) -> dict:
    customer = find_customer(ctx.data_dir, str(args["query"]))
    return {
        "customer_id": customer.customer_id,
        "name": customer.name,
        "plan": customer.plan,
        "mrr_usd": customer.mrr_usd,
        "status": customer.status,
        "started_on": customer.started_on,
        "contact_email": customer.contact_email,
    }


def build_metric_tools(ctx: ToolContext) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="query_metrics",
            description=(
                "Read a named metric from the company metrics table. Returns a monthly series "
                "with the latest and previous values, the definition and the source."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": sorted(DEFINITIONS),
                        "example": "net_mrr_churn",
                    },
                    "months": {"type": "integer", "minimum": 1, "maximum": MAX_MONTHS, "default": 6},
                },
                "required": ["metric"],
                "additionalProperties": False,
            },
            risk="read",
            handler=_query_metrics_handler,
        ),
        ToolSpec(
            name="lookup_customer",
            description=(
                "Look up one customer account by name or id. Returns plan, MRR, status and "
                "the billing contact. One account per call."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2, "example": "Acme Robotics"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            risk="read",
            handler=_lookup_handler,
        ),
    ]
