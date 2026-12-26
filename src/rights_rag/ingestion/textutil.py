"""Shared text normalisation helpers for legal parsers."""

from __future__ import annotations

import hashlib
import re
import unicodedata

NBSP_RE = re.compile(r"[\u00a0\u202f\u2007]")
WHITESPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
AMENDMENT_MARKER_RE = re.compile(
    r"(?:[►▼]\s*[A-Z]?\d*[A-Z]?|[►▼][BC]\d*)",
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(payload: str) -> str:
    return sha256_bytes(payload.encode("utf-8"))


def normalize_space(text: str) -> str:
    cleaned = NBSP_RE.sub(" ", text)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def collapse_inline(text: str) -> str:
    return normalize_space(text.replace("\n", " "))


def strip_amendment_markers(text: str) -> tuple[str, list[str]]:
    markers = [match.group(0).replace(" ", "") for match in AMENDMENT_MARKER_RE.finditer(text)]
    cleaned = AMENDMENT_MARKER_RE.sub(" ", text)
    cleaned = cleaned.replace("►", " ").replace("▼", " ")
    return normalize_space(cleaned), markers
