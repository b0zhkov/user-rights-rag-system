"""Redact and truncate user text before it is stored in traces."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)")
_EGN_RE = re.compile(r"\b\d{10}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b", re.IGNORECASE)
_LONG_DIGIT_RE = re.compile(r"\b\d{6,}\b")

DEFAULT_TRUNCATE = 160


def redact_text(value: str) -> str:
    """Replace common personal identifiers with stable placeholders."""

    redacted = _EMAIL_RE.sub("[redacted-email]", value)
    redacted = _IBAN_RE.sub("[redacted-iban]", redacted)
    redacted = _EGN_RE.sub("[redacted-id]", redacted)
    redacted = _PHONE_RE.sub("[redacted-phone]", redacted)
    redacted = _LONG_DIGIT_RE.sub("[redacted-number]", redacted)
    return redacted


def truncate_text(value: str, *, limit: int = DEFAULT_TRUNCATE) -> str:
    cleaned = " ".join(value.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


def sanitize_trace_text(value: str, *, limit: int = DEFAULT_TRUNCATE) -> str:
    """Redact likely PII, then truncate for the in-memory trace store."""

    return truncate_text(redact_text(value), limit=limit)
