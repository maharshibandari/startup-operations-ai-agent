"""Mask contact details before anything is written to a trace or a committed page.

Emails keep their domain so a trace is still readable ("b***@acme.example.com"). Phone
numbers keep their last two digits. ISO dates and short numbers are left alone: an invoice
month or a created_on date is not a phone number, and masking them would make the trace lie.
"""
from __future__ import annotations

import re

_EMAIL = re.compile(r"([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUMBER_RUN = re.compile(r"(?<![\d/])(\+?\d[\d\s().-]{7,}\d)(?![\d/])")
_PLACEHOLDER = "\x00{}\x00"


def redact_text(text: str) -> str:
    text = _EMAIL.sub(lambda m: f"{m.group(1)}***{m.group(3)}", text)

    protected: list[str] = []

    def stash(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return _PLACEHOLDER.format(len(protected) - 1)

    text = _ISO_DATE.sub(stash, text)

    def phone(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(1))
        if not 9 <= len(digits) <= 15:
            return match.group(0)
        return f"[redacted number ending {digits[-2:]}]"

    text = _NUMBER_RUN.sub(phone, text)
    for index, original in enumerate(protected):
        text = text.replace(_PLACEHOLDER.format(index), original)
    return text


def redact_value(value):
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {key: redact_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    return value
