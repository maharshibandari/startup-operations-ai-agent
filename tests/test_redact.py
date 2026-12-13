from __future__ import annotations

from startup_ops_agent.redact import redact_text, redact_value


def test_email_local_part_is_masked():
    assert redact_text("write to billing@acme.example.com") == "write to b***@acme.example.com"


def test_phone_numbers_are_masked_but_short_numbers_are_not():
    masked = redact_text("call +1 202 555 0143 now")
    assert "555" not in masked
    assert "ending 43" in masked
    assert redact_text("invoice 2026-10 for $250") == "invoice 2026-10 for $250"


def test_iso_dates_are_left_alone():
    assert redact_text("created 2026-12-12, started 2025-02-11") == (
        "created 2026-12-12, started 2025-02-11"
    )


def test_nested_structures_are_redacted():
    payload = {"to": "ops@example.com", "events": [{"body": "mail me at a.b@corp.example.org"}]}
    cleaned = redact_value(payload)
    assert cleaned["to"] == "o***@example.com"
    assert "a.b@" not in str(cleaned)
