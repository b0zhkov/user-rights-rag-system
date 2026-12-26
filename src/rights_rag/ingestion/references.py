"""Rule-based extraction of internal legal cross-references."""

from __future__ import annotations

import re

from rights_rag.ingestion.models import ParsedReference
from rights_rag.ingestion.textutil import normalize_space

ARTICLE_TOKEN = r"\d+[A-Za-zА-Яа-я]?"
PARA_TOKEN = r"\d+[A-Za-zА-Яа-я]?"
LETTER_TOKEN = r"[A-Za-zА-Яа-я]"

EU_EN_ARTICLE_RE = re.compile(
    rf"""
    \bArticles?\s+(?P<article>{ARTICLE_TOKEN})
    (?:
        \s*\(\s*(?P<paragraph>{PARA_TOKEN})\s*\)
        (?:\s*\(\s*(?P<letter>{LETTER_TOKEN})\s*\))?
      | \s*\(\s*(?P<letter_only>{LETTER_TOKEN})\s*\)
    )?
    """,
    re.IGNORECASE | re.VERBOSE,
)
EU_EN_POINT_OF_RE = re.compile(
    rf"""
    \bpoints?\s+\(\s*(?P<letter>{LETTER_TOKEN})\s*\)
    \s+of\s+Article\s+(?P<article>{ARTICLE_TOKEN})
    (?:\s*\(\s*(?P<paragraph>{PARA_TOKEN})\s*\))?
    """,
    re.IGNORECASE | re.VERBOSE,
)
EU_EN_PARAGRAPH_RE = re.compile(
    rf"\bparagraphs?\s+(?P<paragraph>{PARA_TOKEN})\b",
    re.IGNORECASE,
)

EU_BG_ARTICLE_RE = re.compile(
    rf"""
    \bчлен(?:ове)?\s+(?P<article>{ARTICLE_TOKEN})
    (?:
        \s*,?\s*параграф(?:и)?\s+(?P<paragraph>{PARA_TOKEN})
    )?
    (?:
        \s*,?\s*буква\s+(?P<letter>{LETTER_TOKEN})\)?
    )?
    """,
    re.IGNORECASE | re.VERBOSE,
)
EU_BG_PARAGRAPH_RE = re.compile(
    rf"\bпараграф(?:и)?\s+(?P<paragraph>{PARA_TOKEN})\b",
    re.IGNORECASE,
)

BG_ARTICLE_RE = re.compile(
    rf"""
    \bчл\.\s*(?P<article>{ARTICLE_TOKEN})
    (?:
        \s*,?\s*ал\.\s*(?P<paragraph>{PARA_TOKEN})
    )?
    (?:
        \s*,?\s*т\.\s*(?P<point>{PARA_TOKEN})
    )?
    (?:
        \s*,?\s*б\.\s*[„"]?(?P<letter>{LETTER_TOKEN})[„"]?
    )?
    """,
    re.IGNORECASE | re.VERBOSE,
)
BG_ALINEA_RE = re.compile(
    rf"\bал\.\s*(?P<paragraph>{PARA_TOKEN})\b",
    re.IGNORECASE,
)


def extract_references(text: str, *, language: str, jurisdiction: str) -> list[ParsedReference]:
    blob = normalize_space(text)
    found: list[ParsedReference] = []
    seen: set[str] = set()

    def add(reference: ParsedReference) -> None:
        key = reference.to_label.lower()
        if key in seen:
            return
        seen.add(key)
        found.append(reference)

    if jurisdiction == "EU" and language == "en":
        for match in EU_EN_POINT_OF_RE.finditer(blob):
            add(
                _reference(
                    article=match.group("article"),
                    paragraph=match.group("paragraph"),
                    letter=match.group("letter"),
                    language="en",
                    jurisdiction="EU",
                )
            )
        for match in EU_EN_ARTICLE_RE.finditer(blob):
            add(
                _reference(
                    article=match.group("article"),
                    paragraph=match.group("paragraph"),
                    letter=match.group("letter") or match.group("letter_only"),
                    language="en",
                    jurisdiction="EU",
                )
            )
        for match in EU_EN_PARAGRAPH_RE.finditer(blob):
            add(
                _reference(
                    paragraph=match.group("paragraph"),
                    language="en",
                    jurisdiction="EU",
                )
            )
    elif jurisdiction == "EU":
        for match in EU_BG_ARTICLE_RE.finditer(blob):
            add(
                _reference(
                    article=match.group("article"),
                    paragraph=match.group("paragraph"),
                    letter=match.group("letter"),
                    language="bg",
                    jurisdiction="EU",
                )
            )
        for match in EU_BG_PARAGRAPH_RE.finditer(blob):
            add(
                _reference(
                    paragraph=match.group("paragraph"),
                    language="bg",
                    jurisdiction="EU",
                )
            )
    else:
        for match in BG_ARTICLE_RE.finditer(blob):
            add(
                _reference(
                    article=match.group("article"),
                    paragraph=match.group("paragraph"),
                    point=match.group("point"),
                    letter=match.group("letter"),
                    language="bg",
                    jurisdiction="BG",
                )
            )
        for match in BG_ALINEA_RE.finditer(blob):
            add(
                _reference(
                    paragraph=match.group("paragraph"),
                    language="bg",
                    jurisdiction="BG",
                )
            )
    return found


def provision_key(
    *,
    article: str | None = None,
    paragraph: str | None = None,
    point: str | None = None,
    letter: str | None = None,
    chapter: str | None = None,
    section: str | None = None,
) -> str:
    parts: list[str] = []
    if chapter:
        parts.append(f"ch.{chapter}")
    if section:
        parts.append(f"sec.{section}")
    if article:
        parts.append(f"art.{article}")
    if paragraph:
        parts.append(f"para.{paragraph}")
    if point:
        parts.append(f"pt.{point}")
    if letter:
        parts.append(f"let.{letter}")
    return "/".join(parts)


def _reference(
    *,
    language: str,
    jurisdiction: str,
    article: str | None = None,
    paragraph: str | None = None,
    point: str | None = None,
    letter: str | None = None,
) -> ParsedReference:
    if jurisdiction == "BG":
        bits: list[str] = []
        if article:
            bits.append(f"чл. {article}")
        if paragraph:
            bits.append(f"ал. {paragraph}")
        if point:
            bits.append(f"т. {point}")
        if letter:
            bits.append(f"б. {letter}")
        label = ", ".join(bits) if bits else "ал. ?"
    elif language == "en":
        if article and paragraph and letter:
            label = f"Article {article}({paragraph})({letter})"
        elif article and paragraph:
            label = f"Article {article}({paragraph})"
        elif article and letter:
            label = f"Article {article}({letter})"
        elif article:
            label = f"Article {article}"
        else:
            label = f"paragraph {paragraph}"
    else:
        bits = []
        if article:
            bits.append(f"член {article}")
        if paragraph:
            bits.append(f"параграф {paragraph}")
        if letter:
            bits.append(f"буква {letter})")
        label = ", ".join(bits) if bits else f"параграф {paragraph}"
    return ParsedReference(
        to_label=label[:128],
        article=article,
        paragraph=paragraph,
        point=point,
        letter=letter,
    )
