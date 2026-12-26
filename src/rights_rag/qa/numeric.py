"""Deterministic BG/EN extraction of duration, money, and distance claims."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, Field

ClaimKind = str
CanonicalUnit = str

_WS_RE = re.compile(r"\s+")

WORD_NUMBERS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "ninety": 90,
    "hundred": 100,
    "нула": 0,
    "един": 1,
    "една": 1,
    "едно": 1,
    "две": 2,
    "два": 2,
    "три": 3,
    "четири": 4,
    "пет": 5,
    "шест": 6,
    "седем": 7,
    "осем": 8,
    "девет": 9,
    "десет": 10,
    "единадесет": 11,
    "единайсет": 11,
    "дванадесет": 12,
    "дванайсет": 12,
    "тринадесет": 13,
    "тринайсет": 13,
    "четиринадесет": 14,
    "четиринайсет": 14,
    "петнадесет": 15,
    "петнайсет": 15,
    "двадесет": 20,
    "двайсет": 20,
    "тридесет": 30,
    "трийсет": 30,
    "четиридесет": 40,
    "четирийсет": 40,
    "петдесет": 50,
    "шестдесет": 60,
    "шейсет": 60,
    "сто": 100,
}

_WORD_NUMBER_ALT = "|".join(
    sorted((re.escape(word) for word in WORD_NUMBERS), key=len, reverse=True)
)
_DIGIT_NUMBER = r"\d{1,3}(?:[ \u00a0.,]\d{3})+|\d+(?:[.,]\d+)?"
_NUMBER = rf"(?:{_DIGIT_NUMBER}|{_WORD_NUMBER_ALT})"

_DURATION_UNITS: tuple[tuple[str, str], ...] = (
    ("day", r"дни|ден|дена|days?"),
    ("week", r"седмици|седмица|weeks?"),
    ("month", r"месеца|месеци|месец|months?"),
    ("year", r"години|година|years?"),
    ("hour", r"часове|часа|час|hours?"),
)
_DURATION_UNIT_ALT = "|".join(pattern for _unit, pattern in _DURATION_UNITS)
_DURATION_FILLER = r"(?:(?:работни|working|calendar|consecutive|календарни)\s+)?"

_DISTANCE_UNITS = r"километра|километри|километър|kilometres?|kilometers?|км|km"

_CURRENCY_TOKEN = r"евро|eur|€|лева|лев|лв\.?|bgn"

DURATION_RE = re.compile(
    rf"(?<![\w])(?P<number>{_NUMBER})(?:\s*-\s*|\s+){_DURATION_FILLER}(?P<unit>{_DURATION_UNIT_ALT})(?![\w])",
    re.IGNORECASE | re.UNICODE,
)
DISTANCE_RE = re.compile(
    rf"(?<![\w])(?P<number>{_NUMBER})\s*(?P<unit>{_DISTANCE_UNITS})(?![\w])",
    re.IGNORECASE | re.UNICODE,
)
MONEY_PREFIX_RE = re.compile(
    rf"(?<![\w])(?P<currency>{_CURRENCY_TOKEN})\s*(?P<number>{_NUMBER})(?![\w])",
    re.IGNORECASE | re.UNICODE,
)
MONEY_SUFFIX_RE = re.compile(
    rf"(?<![\w])(?P<number>{_NUMBER})\s*(?P<currency>{_CURRENCY_TOKEN})(?![\w])",
    re.IGNORECASE | re.UNICODE,
)


class NumericClaim(BaseModel):
    """A duration, amount, or distance mentioned in an answer or provision."""

    raw: str
    value: float
    unit: CanonicalUnit
    kind: ClaimKind
    start: int = 0
    end: int = 0

    @property
    def key(self) -> tuple[float, str]:
        value = int(self.value) if float(self.value).is_integer() else self.value
        return (float(value), self.unit)

    def canonical(self) -> str:
        value = int(self.value) if float(self.value).is_integer() else self.value
        return f"{value} {self.unit}"


class NumericMismatch(BaseModel):
    claim: str
    canonical: str
    item_kind: str
    item_text: str
    reason: str = "unsupported_numeric_claim"


class NumericVerification(BaseModel):
    claims_checked: int = 0
    mismatches_found: int = 0
    mismatches_dropped: int = 0
    mismatches: list[NumericMismatch] = Field(default_factory=list)


def normalize_claim_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    cleaned = cleaned.replace("ё", "е").replace("Ё", "Е")
    return _WS_RE.sub(" ", cleaned).strip()


def parse_number(raw: str) -> float | None:
    token = normalize_claim_text(raw).casefold()
    if token in WORD_NUMBERS:
        return float(WORD_NUMBERS[token])
    compact = token.replace(" ", "").replace("\u00a0", "")
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", compact):
        return float(compact.replace(",", ""))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", compact):
        return float(compact.replace(".", ""))
    if re.fullmatch(r"\d{1,3}(?: \d{3})+", token):
        return float(token.replace(" ", ""))
    try:
        if "," in compact and "." not in compact:
            compact = compact.replace(",", ".")
        else:
            compact = compact.replace(",", "")
        return float(compact)
    except ValueError:
        return None


def _canonical_duration_unit(unit: str) -> str | None:
    folded = unit.casefold()
    for canonical, pattern in _DURATION_UNITS:
        if re.fullmatch(pattern, folded, flags=re.IGNORECASE):
            return canonical
    return None


def _canonical_currency(token: str) -> str | None:
    folded = token.casefold().rstrip(".")
    if folded in {"евро", "eur", "€"}:
        return "EUR"
    if folded in {"лв", "лев", "лева", "bgn"}:
        return "BGN"
    return None


def _overlaps(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(start < other_end and end > other_start for other_start, other_end in spans)


def extract_numeric_claims(text: str) -> list[NumericClaim]:
    """Extract duration, money, and distance claims from BG or EN text."""

    haystack = normalize_claim_text(text)
    if not haystack:
        return []
    found: list[NumericClaim] = []
    occupied: list[tuple[int, int]] = []

    def _add(match: re.Match[str], *, value: float, unit: str, kind: str) -> None:
        start, end = match.span()
        if _overlaps(start, end, occupied):
            return
        occupied.append((start, end))
        found.append(
            NumericClaim(
                raw=match.group(0),
                value=value,
                unit=unit,
                kind=kind,
                start=start,
                end=end,
            )
        )

    for match in MONEY_PREFIX_RE.finditer(haystack):
        value = parse_number(match.group("number"))
        currency = _canonical_currency(match.group("currency"))
        if value is None or currency is None:
            continue
        _add(match, value=value, unit=currency, kind="money")
    for match in MONEY_SUFFIX_RE.finditer(haystack):
        value = parse_number(match.group("number"))
        currency = _canonical_currency(match.group("currency"))
        if value is None or currency is None:
            continue
        _add(match, value=value, unit=currency, kind="money")
    for match in DISTANCE_RE.finditer(haystack):
        value = parse_number(match.group("number"))
        if value is None:
            continue
        _add(match, value=value, unit="km", kind="distance")
    for match in DURATION_RE.finditer(haystack):
        value = parse_number(match.group("number"))
        unit = _canonical_duration_unit(match.group("unit"))
        if value is None or unit is None:
            continue
        _add(match, value=value, unit=unit, kind="duration")

    found.sort(key=lambda item: item.start)
    return found


def claim_keys(text: str) -> set[tuple[float, str]]:
    return {claim.key for claim in extract_numeric_claims(text)}


def collect_supported_keys(texts: Iterable[str]) -> set[tuple[float, str]]:
    supported: set[tuple[float, str]] = set()
    for text in texts:
        supported.update(claim_keys(text))
    return supported


def unsupported_claims(
    text: str,
    supported: set[tuple[float, str]],
) -> list[NumericClaim]:
    return [claim for claim in extract_numeric_claims(text) if claim.key not in supported]
