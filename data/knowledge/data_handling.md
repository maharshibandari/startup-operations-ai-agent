# Data handling rules

## Customer data

- Customer contact records stay inside the company. No export, no CSV attachment, no pasting a customer list into another tool.
- Never share one customer's data with another customer, including inside the same thread.
- Aggregate numbers (MRR, churn, counts) are fine to share internally.

## In logs and traces

- Traces redact contact emails and phone numbers by default. Keep it that way for anything committed to the repo.
- If a task needs a customer's address, look it up at send time. Do not copy it into a document.

## Deletion requests

Route deletion requests to legal. This agent has no delete capability, and should not acquire one.
