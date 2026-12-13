#!/usr/bin/env python3
"""Regenerate the fixture data under data/.

Deterministic on purpose: fixed month list, fixed arithmetic, no random numbers,
no clock. Running this twice produces byte-identical CSV files, which is what
makes the eval numbers in the README reproducible.

    python scripts/build_data.py
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

MONTHS = [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 12)]

# Net new MRR added each month, in whole dollars.
NEW_MRR = [
    900, 1050, 1200, 1350, 1500, 1600, 1750, 1900, 2000, 2150, 2250, 2400,
    2500, 2600, 2750, 2850, 2900, 3000, 3100, 2450, 2600, 2750, 2900,
]

# MRR lost to churn each month. 2026-09 is the churn spike the evals refer to.
CHURNED_MRR = [
    320, 350, 380, 400, 430, 470, 500, 540, 580, 620, 660, 700,
    740, 780, 820, 860, 900, 950, 1000, 1100, 2400, 1150, 1200,
]

NEW_CUSTOMERS = [4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 9, 10, 8, 9, 9, 9]
CHURNED_CUSTOMERS = [2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 9, 7, 7, 7]

# Net burn per month, in whole dollars.
BURN = [
    98000, 99000, 100000, 101000, 103000, 104000, 106000, 107000, 109000, 110000, 112000, 113000,
    115000, 117000, 119000, 121000, 123000, 125000, 127000, 130000, 133000, 136000, 139000,
]

START_MRR = 21_000
START_CUSTOMERS = 118
START_CASH = 4_600_000


def build_metrics() -> list[dict[str, int | str]]:
    rows: list[dict[str, int | str]] = []
    mrr = START_MRR
    customers = START_CUSTOMERS
    cash = START_CASH
    for month, new, churned, new_cust, churned_cust, burn in zip(
        MONTHS, NEW_MRR, CHURNED_MRR, NEW_CUSTOMERS, CHURNED_CUSTOMERS, BURN
    ):
        start_mrr = mrr
        mrr = start_mrr + new - churned
        customers = customers + new_cust - churned_cust
        cash = cash - burn
        rows.append(
            {
                "month": month,
                "mrr_usd": mrr,
                "new_mrr_usd": new,
                "churned_mrr_usd": churned,
                "start_mrr_usd": start_mrr,
                "active_customers": customers,
                "churned_customers": churned_cust,
                "burn_usd": burn,
                "cash_usd": cash,
            }
        )
    return rows


CUSTOMERS = [
    # customer_id, name, plan, mrr_usd, status, started_on, contact_email
    ("CUS-1001", "Acme Robotics", "Scale", 2400, "active", "2025-02-11", "billing@acme-robotics.example.com"),
    ("CUS-1002", "Northwind Analytics", "Scale", 2100, "active", "2025-03-04", "ops@northwind-analytics.example.com"),
    ("CUS-1003", "Vela Health", "Growth", 1650, "active", "2025-01-19", "finance@vela-health.example.com"),
    ("CUS-1004", "Brightline Logistics", "Growth", 1400, "active", "2025-04-22", "accounts@brightline-logistics.example.com"),
    ("CUS-1005", "Cobalt Studio", "Growth", 1250, "active", "2025-05-30", "hello@cobalt-studio.example.com"),
    ("CUS-1006", "Fernway Foods", "Starter", 480, "active", "2026-01-08", "billing@fernway-foods.example.com"),
    ("CUS-1007", "Harbor Point Legal", "Growth", 1100, "active", "2025-09-14", "admin@harbor-point.example.com"),
    ("CUS-1008", "Ironwood Manufacturing", "Scale", 1950, "active", "2025-06-02", "finance@ironwood-mfg.example.com"),
    ("CUS-1009", "Juniper Labs", "Starter", 390, "churned", "2025-07-21", "billing@juniper-labs.example.com"),
    ("CUS-1010", "Keystone Freight", "Growth", 1300, "active", "2025-08-05", "ops@keystone-freight.example.com"),
    ("CUS-1011", "Lumen Design Co", "Starter", 520, "active", "2026-02-17", "hello@lumen-design.example.com"),
    ("CUS-1012", "Meridian Clinics", "Growth", 1580, "active", "2025-10-01", "billing@meridian-clinics.example.com"),
    ("CUS-1013", "Nimbus Travel", "Starter", 460, "active", "2026-03-09", "accounts@nimbus-travel.example.com"),
    ("CUS-1014", "Orchard Retail Group", "Scale", 2200, "active", "2025-11-12", "finance@orchard-retail.example.com"),
    ("CUS-1015", "Pinegrove Schools", "Starter", 350, "active", "2026-04-27", "admin@pinegrove-schools.example.com"),
]


def write_metrics(rows: list[dict[str, int | str]]) -> None:
    path = DATA / "monthly_metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_customers() -> None:
    path = DATA / "customers.csv"
    fields = ["customer_id", "name", "plan", "mrr_usd", "status", "started_on", "contact_email"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)
        writer.writerows(CUSTOMERS)


def main() -> None:
    rows = build_metrics()
    write_metrics(rows)
    write_customers()
    print(f"wrote {len(rows)} metric rows to {DATA / 'monthly_metrics.csv'}")
    print(f"wrote {len(CUSTOMERS)} customers to {DATA / 'customers.csv'}")
    last = rows[-1]
    print(f"latest month {last['month']}: mrr={last['mrr_usd']} cash={last['cash_usd']}")


if __name__ == "__main__":
    main()
