# Metric definitions

## MRR

Monthly recurring revenue at the end of the month, in USD, from active subscriptions only. One-off fees, credits and services revenue are excluded.

## Net MRR churn

Churned MRR divided by the MRR at the start of the month, as a percentage. Expansion is not netted out, so this is the pessimistic version. It is the one we report.

## Active customers

Accounts with at least one active subscription at month end. `data/customers.csv` holds the 15 largest accounts, not the full book, so do not reconcile it against this number.

## Net burn

Cash out minus cash in for the month. Salaries, infrastructure and vendor spend are included.

## Runway

Cash at month end divided by the average net burn of the trailing three months, reported in months. It is a straight-line estimate: it assumes burn and revenue stay where they are.
