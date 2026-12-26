"""Parser for official Bulgarian statutory PDF, DOCX, and plain-text sources."""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path

from rights_rag.ingestion.models import ParsedDocument, ParsedProvision
from rights_rag.ingestion.references import extract_references, provision_key
from rights_rag.ingestion.textutil import collapse_inline, normalize_space, sha256_bytes

CHAPTER_RE = re.compile(
    r"^Глава\s+(?P<number>[А-Яа-яIVXLCDM0-9]+)\.?\s*(?P<heading>.*)$",
)
SECTION_RE = re.compile(
    r"^Раздел\s+(?P<number>[А-Яа-яIVXLCDM0-9]+)\.?\s*(?P<heading>.*)$",
)
ARTICLE_RE = re.compile(
    r"^Чл\.\s*(?P<number>\d+[А-Яа-яA-Za-z]?)\.\s*(?P<rest>.*)$",
)
ALINEA_RE = re.compile(r"^\((?P<number>\d+[А-Яа-яA-Za-z]?)\)\s*(?P<rest>.*)$")
POINT_RE = re.compile(r"^(?P<number>\d+[А-Яа-яA-Za-z]?)\.\s+(?P<rest>.+)$")
LETTER_RE = re.compile(r"^(?P<letter>[а-яa-z])\)\s+(?P<rest>.+)$", re.IGNORECASE)
AMENDMENT_RE = re.compile(
    r"\((?:Изм\.|Доп\.|Нов|Отм\.|Предишн|Загл\.)[^)]*\)",
    re.IGNORECASE,
)
FOOTER_RE = re.compile(
    r"^(?:Източник:.*|Правно-информационни системи.*|\d{2}\.\d{2}\.\d{4}\s*г\.?)$",
    re.IGNORECASE,
)
PAGE_NUMBER_RE = re.compile(r"^\d{1,4}$")
SKIP_PREFIXES = (
    "КОДЕКС НА ТРУДА",
    "ЗАКОН ЗА",
    "В сила от",
    "Обн.",
    "ДВ.",
)


class BgParseError(ValueError):
    """Raised when a Bulgarian statutory file cannot be parsed."""


def parse_bg_file(
    path: Path,
    *,
    document_slug: str,
    document_type: str,
    title_bg: str,
    title_en: str | None,
    domains: list[str],
    version_label: str,
    source_url: str,
    retrieved_at: datetime,
    valid_from: date | None = None,
    is_in_force: bool = True,
    applies_from_note: str | None = None,
) -> ParsedDocument:
    payload = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = extract_pdf_text(path)
        content_format = "pdf"
    elif suffix == ".docx":
        text = extract_docx_text(path)
        content_format = "docx"
    elif suffix in {".txt", ".text"}:
        text = payload.decode("utf-8")
        content_format = "text"
    else:
        raise BgParseError(f"unsupported Bulgarian source format: {path.suffix}")
    return parse_bg_text(
        text,
        document_slug=document_slug,
        document_type=document_type,
        title_bg=title_bg,
        title_en=title_en,
        domains=domains,
        version_label=version_label,
        source_url=source_url,
        retrieved_at=retrieved_at,
        valid_from=valid_from,
        is_in_force=is_in_force,
        applies_from_note=applies_from_note,
        content_format=content_format,
        storage_path=str(path),
        sha256=sha256_bytes(payload),
    )


def parse_bg_text(
    text: str,
    *,
    document_slug: str,
    document_type: str,
    title_bg: str,
    title_en: str | None,
    domains: list[str],
    version_label: str,
    source_url: str,
    retrieved_at: datetime,
    valid_from: date | None = None,
    is_in_force: bool = True,
    applies_from_note: str | None = None,
    content_format: str = "text",
    storage_path: str | None = None,
    sha256: str | None = None,
) -> ParsedDocument:
    provisions = parse_bg_structure(text)
    if not any(item.level == "article" for item in provisions):
        raise BgParseError(f"no articles extracted from {document_slug}")
    digest = sha256 or sha256_bytes(text.encode("utf-8"))
    return ParsedDocument(
        document_slug=document_slug,
        jurisdiction="BG",
        document_type=document_type,  # type: ignore[arg-type]
        celex=None,
        title_bg=title_bg,
        title_en=title_en,
        domains=domains,
        version_label=version_label,
        language="bg",
        valid_from=valid_from,
        is_in_force=is_in_force,
        applies_from_note=applies_from_note,
        source_url=source_url,
        retrieved_at=retrieved_at,
        sha256=digest,
        content_format=content_format,  # type: ignore[arg-type]
        storage_path=storage_path,
        provisions=provisions,
    )


def extract_pdf_text(path: Path) -> str:
    import pymupdf

    document = pymupdf.open(path)
    try:
        pages = [page.get_text("text") for page in document]
    finally:
        document.close()
    return "\n".join(pages)


def extract_docx_text(path: Path) -> str:
    from docx import Document as DocxDocument

    document = DocxDocument(str(path))
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def parse_bg_structure(text: str) -> list[ParsedProvision]:
    lines = _prepare_lines(text)
    builder = _BgBuilder()
    chapter: str | None = None
    section: str | None = None
    article: str | None = None
    alinea: str | None = None
    point: str | None = None
    pending_heading: str | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        chapter_match = CHAPTER_RE.match(line)
        section_match = SECTION_RE.match(line)
        article_match = ARTICLE_RE.match(line)
        if chapter_match:
            number = chapter_match.group("number").rstrip(".")
            heading = collapse_inline(chapter_match.group("heading"))
            if not heading and index + 1 < len(lines) and _is_heading_line(lines[index + 1]):
                heading = lines[index + 1]
                index += 1
            elif heading and _is_heading_line(heading):
                pass
            chapter = number
            section = None
            article = None
            alinea = None
            point = None
            builder.add(
                key=provision_key(chapter=number),
                level="chapter",
                number=number,
                label_display=f"Глава {number}",
                heading=heading or None,
                text=heading or f"Глава {number}",
            )
            pending_heading = None
            index += 1
            continue
        if section_match:
            number = section_match.group("number").rstrip(".")
            heading = collapse_inline(section_match.group("heading"))
            if (
                not heading
                and index + 1 < len(lines)
                and (
                    _is_heading_line(lines[index + 1]) or _looks_like_short_title(lines[index + 1])
                )
            ):
                heading = lines[index + 1]
                index += 1
            section = number
            article = None
            alinea = None
            point = None
            builder.add(
                key=provision_key(chapter=chapter, section=number),
                level="section",
                number=number,
                label_display=f"Раздел {number}",
                heading=heading or None,
                text=heading or f"Раздел {number}",
                parent_key=provision_key(chapter=chapter) if chapter else None,
            )
            pending_heading = None
            index += 1
            continue
        if article_match:
            number = article_match.group("number")
            rest = article_match.group("rest")
            notes, remainder = _split_amendment_notes(rest)
            article = number
            alinea = None
            point = None
            parent_key = None
            if section:
                parent_key = provision_key(chapter=chapter, section=section)
            elif chapter:
                parent_key = provision_key(chapter=chapter)
            heading = pending_heading
            pending_heading = None
            article_key = provision_key(article=number)
            builder.add(
                key=article_key,
                level="article",
                number=number,
                label_display=f"Чл. {number}",
                heading=heading,
                text=remainder or heading or f"Чл. {number}",
                parent_key=parent_key,
                amendment_notes=notes,
            )
            if remainder:
                alinea_match = ALINEA_RE.match(remainder)
                if alinea_match:
                    alinea = alinea_match.group("number")
                    alinea_notes, alinea_rest = _split_amendment_notes(alinea_match.group("rest"))
                    builder.add(
                        key=provision_key(article=number, paragraph=alinea),
                        level="paragraph",
                        number=alinea,
                        label_display=f"ал. {alinea}",
                        text=alinea_rest,
                        parent_key=article_key,
                        amendment_notes=alinea_notes,
                        subdivision_kind="alineya",
                    )
                elif heading is None and _looks_like_article_heading(remainder):
                    builder.set_heading(article_key, remainder)
            index += 1
            continue

        if article is None:
            if _is_heading_line(line) or _looks_like_short_title(line):
                pending_heading = line
            index += 1
            continue

        if _is_heading_line(line) or _looks_like_short_title(line):
            current = builder.get(provision_key(article=article))
            if current is not None and current.text in {current.label_display, current.heading}:
                builder.set_heading(provision_key(article=article), line)
            else:
                pending_heading = line
                article = None
                alinea = None
                point = None
            index += 1
            continue

        alinea_match = ALINEA_RE.match(line)
        point_match = POINT_RE.match(line)
        letter_match = LETTER_RE.match(line)
        if alinea_match:
            alinea = alinea_match.group("number")
            point = None
            notes, rest = _split_amendment_notes(alinea_match.group("rest"))
            builder.add(
                key=provision_key(article=article, paragraph=alinea),
                level="paragraph",
                number=alinea,
                label_display=f"ал. {alinea}",
                text=rest,
                parent_key=provision_key(article=article),
                amendment_notes=notes,
                subdivision_kind="alineya",
            )
            builder.append_text(provision_key(article=article), f"({alinea}) {rest}".strip())
            index += 1
            continue
        if point_match and (alinea is not None or article is not None):
            point = point_match.group("number")
            parent_key = (
                provision_key(article=article, paragraph=alinea)
                if alinea
                else provision_key(article=article)
            )
            builder.add(
                key=provision_key(article=article, paragraph=alinea, point=point),
                level="point",
                number=point,
                label_display=f"т. {point}",
                text=point_match.group("rest"),
                parent_key=parent_key,
                subdivision_kind="point",
            )
            builder.append_text(provision_key(article=article), line)
            if alinea:
                builder.append_text(provision_key(article=article, paragraph=alinea), line)
            index += 1
            continue
        if letter_match:
            letter = letter_match.group("letter")
            parent_key = (
                provision_key(article=article, paragraph=alinea, point=point)
                if point
                else (
                    provision_key(article=article, paragraph=alinea)
                    if alinea
                    else provision_key(article=article)
                )
            )
            builder.add(
                key=provision_key(article=article, paragraph=alinea, point=point, letter=letter),
                level="letter",
                number=letter,
                label_display=f"б. {letter}",
                text=letter_match.group("rest"),
                parent_key=parent_key,
                subdivision_kind="letter",
            )
            builder.append_text(provision_key(article=article), line)
            index += 1
            continue

        target = provision_key(article=article)
        if point:
            target = provision_key(article=article, paragraph=alinea, point=point)
        elif alinea:
            target = provision_key(article=article, paragraph=alinea)
        builder.append_text(target, line)
        if target != provision_key(article=article):
            builder.append_text(provision_key(article=article), line)
        index += 1
    return builder.items


class _BgBuilder:
    def __init__(self) -> None:
        self.items: list[ParsedProvision] = []
        self._index: dict[str, ParsedProvision] = {}
        self._ordinal = 0

    def add(
        self,
        *,
        key: str,
        level: str,
        label_display: str,
        text: str,
        parent_key: str | None = None,
        number: str | None = None,
        heading: str | None = None,
        amendment_notes: str | None = None,
        subdivision_kind: str | None = None,
    ) -> ParsedProvision:
        cleaned = normalize_space(text)
        provision = ParsedProvision(
            key=key,
            level=level,  # type: ignore[arg-type]
            number=number,
            label_display=label_display,
            parent_key=parent_key,
            heading=heading,
            text=cleaned or label_display,
            amendment_notes=amendment_notes,
            subdivision_kind=subdivision_kind,  # type: ignore[arg-type]
            ordinal=self._ordinal,
            language="bg",
            references=extract_references(cleaned, language="bg", jurisdiction="BG"),
        )
        self._ordinal += 1
        self.items.append(provision)
        self._index[key] = provision
        return provision

    def append_text(self, key: str, extra: str) -> None:
        provision = self._index.get(key)
        if provision is None:
            return
        merged = normalize_space(f"{provision.text} {extra}".strip())
        provision.text = merged
        provision.references = extract_references(merged, language="bg", jurisdiction="BG")

    def get(self, key: str) -> ParsedProvision | None:
        return self._index.get(key)

    def set_heading(self, key: str, heading: str) -> None:
        provision = self._index.get(key)
        if provision is None:
            return
        provision.heading = heading
        if provision.text in {provision.label_display, heading}:
            provision.text = heading


def _prepare_lines(text: str) -> list[str]:
    raw_lines = [collapse_inline(line) for line in text.splitlines()]
    filtered: list[str] = []
    for line in raw_lines:
        if not line:
            continue
        if FOOTER_RE.match(line) or PAGE_NUMBER_RE.match(line):
            continue
        filtered.append(line)
    return _join_wrapped_lines(filtered)


def _join_wrapped_lines(lines: list[str]) -> list[str]:
    joined: list[str] = []
    for line in lines:
        if joined and _is_continuation(joined[-1], line):
            joined[-1] = collapse_inline(f"{joined[-1]} {line}")
        else:
            joined.append(line)
    return joined


def _is_continuation(previous: str, current: str) -> bool:
    if _starts_structure(current) or _is_heading_line(current) or _looks_like_short_title(current):
        return False
    if _is_heading_line(previous) or _looks_like_short_title(previous):
        return False
    if previous.endswith("-") and current[:1].islower():
        return True
    return True


def _starts_structure(line: str) -> bool:
    return bool(
        CHAPTER_RE.match(line)
        or SECTION_RE.match(line)
        or ARTICLE_RE.match(line)
        or ALINEA_RE.match(line)
        or POINT_RE.match(line)
        or LETTER_RE.match(line)
    )


def _is_heading_line(line: str) -> bool:
    if _starts_structure(line):
        return False
    if any(line.startswith(prefix) for prefix in SKIP_PREFIXES):
        return False
    letters = [char for char in line if char.isalpha()]
    if len(letters) < 4:
        return False
    uppercase = sum(1 for char in letters if char.isupper())
    return uppercase / len(letters) >= 0.7 and len(line) < 120


def _looks_like_short_title(line: str) -> bool:
    if _starts_structure(line) or _is_heading_line(line):
        return False
    if len(line) > 110 or line.endswith((".", ";", ":", "!", "?")):
        return False
    return line[:1].isupper() and "чл." not in line.lower()


def _looks_like_article_heading(text: str) -> bool:
    return _looks_like_short_title(text) or _is_heading_line(text)


def _split_amendment_notes(text: str) -> tuple[str | None, str]:
    notes = [collapse_inline(match.group(0)) for match in AMENDMENT_RE.finditer(text)]
    remainder = AMENDMENT_RE.sub(" ", text)
    remainder = normalize_space(remainder)
    if not notes:
        return None, remainder
    return "; ".join(notes), remainder
