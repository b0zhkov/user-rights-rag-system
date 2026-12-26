"""Structure-aware parser for CELLAR Formex XML, XHTML, and HTML fallbacks."""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Iterable
from datetime import date, datetime
from typing import Any

from lxml import etree, html

from rights_rag.constants import LanguageCode
from rights_rag.ingestion.models import ParsedDocument, ParsedProvision
from rights_rag.ingestion.references import extract_references, provision_key
from rights_rag.ingestion.textutil import (
    collapse_inline,
    normalize_space,
    sha256_bytes,
    strip_amendment_markers,
)

ARTICLE_TITLE_RE = re.compile(
    r"^(?:Article|Член)\s+(?P<number>\d+[A-Za-zА-Яа-я]?)\s*$",
    re.IGNORECASE,
)
CHAPTER_RE = re.compile(
    r"^(?:CHAPTER|ГЛАВА)\s+(?P<number>[IVXLCDM]+|\d+[A-Za-zА-Яа-я]?)\b",
    re.IGNORECASE,
)
SECTION_RE = re.compile(
    r"^(?:SECTION|РАЗДЕЛ)\s+(?P<number>[IVXLCDM]+|\d+[A-Za-zА-Яа-я]?)\b",
    re.IGNORECASE,
)
PARAG_NO_RE = re.compile(r"^(?P<number>\d+[A-Za-zА-Яа-я]?)\.?$")
POINT_NO_RE = re.compile(r"^(?P<number>\d+[A-Za-zА-Яа-я]?)[.)]$")
LETTER_NO_RE = re.compile(r"^\(?(?P<letter>[A-Za-zА-Яа-я])\)$")
HTML_ARTICLE_RE = re.compile(
    r"^(?:Article|Член)\s+(?P<number>\d+[A-Za-zА-Яа-я]?)\s*$",
    re.IGNORECASE,
)
QUOTED_TITLE_RE = re.compile(r"^[„\"«]")


class EuParseError(ValueError):
    """Raised when an EU legal payload cannot be parsed."""


def parse_eu_payload(
    payload: bytes,
    *,
    language: LanguageCode,
    document_slug: str,
    document_type: str,
    celex: str,
    version_label: str,
    title_bg: str,
    title_en: str | None,
    domains: list[str],
    source_url: str,
    retrieved_at: datetime,
    valid_from: date | None = None,
    is_in_force: bool = True,
    applies_from_note: str | None = None,
    content_format: str | None = None,
    storage_path: str | None = None,
    sha256: str | None = None,
) -> ParsedDocument:
    digest = sha256 or sha256_bytes(payload)
    detected = content_format or detect_eu_format(payload)
    if detected == "formex":
        provisions = parse_formex(extract_formex_xml(payload), language=language)
    elif detected in {"xhtml", "html"}:
        provisions = parse_markup(payload, language=language, content_format=detected)
    else:
        raise EuParseError(f"unsupported EU content format: {detected}")

    if not any(item.level == "article" for item in provisions):
        raise EuParseError(f"no articles extracted from {celex} ({language}, {detected})")

    return ParsedDocument(
        document_slug=document_slug,
        jurisdiction="EU",
        document_type=document_type,  # type: ignore[arg-type]
        celex=celex,
        title_bg=title_bg,
        title_en=title_en,
        domains=domains,
        version_label=version_label,
        language=language,
        valid_from=valid_from,
        is_in_force=is_in_force,
        applies_from_note=applies_from_note,
        source_url=source_url,
        retrieved_at=retrieved_at,
        sha256=digest,
        content_format=detected,  # type: ignore[arg-type]
        storage_path=storage_path,
        provisions=provisions,
    )


def detect_eu_format(payload: bytes) -> str:
    if payload.startswith(b"PK"):
        return "formex"
    head = payload[:800].lstrip().lower()
    if head.startswith(b"<?xml") and b"<act" in payload[:2000].lower():
        return "formex"
    if b"cons.act" in payload[:2000].lower() or b"<article" in payload[:4000].lower():
        return "formex"
    if b"xhtml" in head or b"eli-subdivision" in payload[:4000].lower():
        return "xhtml"
    return "html"


def extract_formex_xml(payload: bytes) -> bytes:
    if not payload.startswith(b"PK"):
        return payload
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".xml") and not _is_formex_sidecar(name)
        ]
        if not names:
            raise EuParseError("Formex ZIP does not contain an XML act")
        ranked = sorted(names, key=_formex_member_rank)
        for name in ranked:
            payload_xml = archive.read(name)
            if _looks_like_formex_act(payload_xml):
                return payload_xml
        return archive.read(ranked[0])


def parse_formex(xml_payload: bytes, *, language: LanguageCode) -> list[ParsedProvision]:
    try:
        root = etree.fromstring(xml_payload)
    except etree.XMLSyntaxError as exc:
        raise EuParseError(f"invalid Formex XML: {exc}") from exc

    container = _first_local(root, "ENACTING.TERMS")
    if container is None:
        cons_doc = _first_local(root, "CONS.DOC")
        container = cons_doc if cons_doc is not None else root

    builder = _ProvisionBuilder(language=language, jurisdiction="EU")
    _walk_formex(container, builder, chapter=None, section=None)
    return builder.items


def parse_markup(
    payload: bytes, *, language: LanguageCode, content_format: str
) -> list[ParsedProvision]:
    parser = html.HTMLParser(encoding="utf-8")
    try:
        document = html.fromstring(payload, parser=parser)
    except (etree.ParserError, ValueError) as exc:
        raise EuParseError(f"invalid {content_format} markup: {exc}") from exc

    builder = _ProvisionBuilder(language=language, jurisdiction="EU")
    if _parse_eli_subdivisions(document, builder):
        return builder.items
    if _parse_titled_articles(document, builder, title_class="title-article-norm"):
        return builder.items
    if _parse_titled_articles(document, builder, title_class="oj-ti-art"):
        return builder.items
    if _parse_titled_articles(document, builder, title_class="ti-art"):
        return builder.items
    if _parse_html_fallback(document, builder):
        return builder.items
    raise EuParseError("no recognised EU article markup found")


class _ProvisionBuilder:
    def __init__(self, *, language: LanguageCode, jurisdiction: str) -> None:
        self.language = language
        self.jurisdiction = jurisdiction
        self.items: list[ParsedProvision] = []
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
        cleaned, markers = strip_amendment_markers(text)
        notes = amendment_notes
        if markers:
            marker_note = "markers: " + ", ".join(dict.fromkeys(markers))
            notes = f"{notes}; {marker_note}" if notes else marker_note
        provision = ParsedProvision(
            key=key,
            level=level,  # type: ignore[arg-type]
            number=number,
            label_display=label_display[:128],
            parent_key=parent_key,
            heading=heading,
            text=cleaned or label_display,
            amendment_notes=notes,
            subdivision_kind=subdivision_kind,  # type: ignore[arg-type]
            ordinal=self._ordinal,
            language=self.language,
            references=extract_references(
                cleaned, language=self.language, jurisdiction=self.jurisdiction
            ),
        )
        self._ordinal += 1
        self.items.append(provision)
        return provision


def _walk_formex(
    node: etree._Element,
    builder: _ProvisionBuilder,
    *,
    chapter: str | None,
    section: str | None,
) -> None:
    for child in node:
        name = _local(child)
        if not name:
            continue
        if name == "DIVISION":
            _handle_formex_division(child, builder, chapter=chapter, section=section)
        elif name == "ARTICLE":
            _handle_formex_article(child, builder, chapter=chapter, section=section)
        elif name in {"ENACTING.TERMS", "CONS.DOC", "CONS.ACT"}:
            _walk_formex(child, builder, chapter=chapter, section=section)


def _handle_formex_division(
    node: etree._Element,
    builder: _ProvisionBuilder,
    *,
    chapter: str | None,
    section: str | None,
) -> None:
    title = _division_title(node)
    heading = _division_heading(node)
    chapter_match = CHAPTER_RE.match(title)
    section_match = SECTION_RE.match(title)
    next_chapter = chapter
    next_section = section
    parent_key = None
    if chapter:
        parent_key = provision_key(chapter=chapter)
    if chapter_match:
        number = chapter_match.group("number")
        next_chapter = number
        next_section = None
        builder.add(
            key=provision_key(chapter=number),
            level="chapter",
            number=number,
            label_display=title or f"Chapter {number}",
            heading=heading,
            text=heading or title,
        )
        parent_key = provision_key(chapter=number)
    elif section_match:
        number = section_match.group("number")
        next_section = number
        builder.add(
            key=provision_key(chapter=chapter, section=number),
            level="section",
            number=number,
            label_display=title or f"Section {number}",
            heading=heading,
            text=heading or title,
            parent_key=provision_key(chapter=chapter) if chapter else None,
        )
        parent_key = provision_key(chapter=chapter, section=number)
    _walk_formex(node, builder, chapter=next_chapter, section=next_section)
    _ = parent_key


def _handle_formex_article(
    node: etree._Element,
    builder: _ProvisionBuilder,
    *,
    chapter: str | None,
    section: str | None,
) -> None:
    title_el = _child_local(node, "TI.ART")
    title = collapse_inline(_element_text(title_el)) if title_el is not None else ""
    number = _article_number(title, node.get("IDENTIFIER"))
    heading_el = _child_local(node, "STI.ART")
    heading = collapse_inline(_element_text(heading_el)) if heading_el is not None else None
    parent_key = None
    if section:
        parent_key = provision_key(chapter=chapter, section=section)
    elif chapter:
        parent_key = provision_key(chapter=chapter)
    article_key = provision_key(article=number)
    body_parts: list[str] = []
    paragraphs = [child for child in node if _local(child) == "PARAG"]
    alineas = [child for child in node if _local(child) == "ALINEA"]

    article_text_holder = {"text": ""}
    builder.add(
        key=article_key,
        level="article",
        number=number,
        label_display=title or _default_article_label(number, builder.language),
        heading=heading,
        text=heading or title or article_key,
        parent_key=parent_key,
    )

    if paragraphs:
        for index, parag in enumerate(paragraphs, start=1):
            para_no = _paragraph_number(parag, fallback=str(index))
            para_text = _formex_block_text(parag)
            body_parts.append(para_text)
            para_key = provision_key(article=number, paragraph=para_no)
            builder.add(
                key=para_key,
                level="paragraph",
                number=para_no,
                label_display=_paragraph_label(para_no, builder.language, "paragraph"),
                text=para_text,
                parent_key=article_key,
                subdivision_kind="paragraph",
            )
            _add_formex_lists(
                parag,
                builder,
                article=number,
                paragraph=para_no,
                parent_key=para_key,
            )
    else:
        for alinea in alineas:
            alinea_text = _formex_block_text(alinea)
            if alinea_text:
                body_parts.append(alinea_text)
            _add_formex_lists(
                alinea,
                builder,
                article=number,
                paragraph=None,
                parent_key=article_key,
            )

    article_text = normalize_space("\n".join(part for part in body_parts if part))
    article_text_holder["text"] = article_text
    for item in builder.items:
        if item.key == article_key:
            item.text = article_text or item.text
            item.references = extract_references(
                item.text, language=builder.language, jurisdiction="EU"
            )
            break


def _add_formex_lists(
    node: etree._Element,
    builder: _ProvisionBuilder,
    *,
    article: str,
    paragraph: str | None,
    parent_key: str,
) -> None:
    for lst in node.iter():
        if _local(lst) != "LIST" or not _is_article_level_list(lst, node):
            continue
        for item in lst:
            if _local(item) != "ITEM":
                continue
            marker, item_text = _formex_item_parts(item)
            if not item_text:
                continue
            point_match = POINT_NO_RE.match(marker)
            letter_match = LETTER_NO_RE.match(marker)
            if point_match:
                point = point_match.group("number")
                key = provision_key(article=article, paragraph=paragraph, point=point)
                builder.add(
                    key=key,
                    level="point",
                    number=point,
                    label_display=marker,
                    text=item_text,
                    parent_key=parent_key,
                    subdivision_kind="point",
                )
                if not _inside_quotation(item):
                    _add_nested_letters(
                        item,
                        builder,
                        article=article,
                        paragraph=paragraph,
                        point=point,
                        parent_key=key,
                    )
            elif letter_match:
                letter = letter_match.group("letter")
                key = provision_key(article=article, paragraph=paragraph, letter=letter)
                builder.add(
                    key=key,
                    level="letter",
                    number=letter,
                    label_display=marker,
                    text=item_text,
                    parent_key=parent_key,
                    subdivision_kind="letter",
                )


def _add_nested_letters(
    node: etree._Element,
    builder: _ProvisionBuilder,
    *,
    article: str,
    paragraph: str | None,
    point: str,
    parent_key: str,
) -> None:
    for lst in node.iter():
        if _local(lst) != "LIST" or _inside_quotation(lst):
            continue
        parent = lst.getparent()
        nested_article = False
        current = lst
        while current is not None and current is not node:
            if _local(current) == "ARTICLE":
                nested_article = True
                break
            current = current.getparent()
        if nested_article:
            continue
        _ = parent
        for item in lst:
            if _local(item) != "ITEM":
                continue
            marker, item_text = _formex_item_parts(item)
            letter_match = LETTER_NO_RE.match(marker)
            if not letter_match or not item_text:
                continue
            letter = letter_match.group("letter")
            builder.add(
                key=provision_key(article=article, paragraph=paragraph, point=point, letter=letter),
                level="letter",
                number=letter,
                label_display=marker,
                text=item_text,
                parent_key=parent_key,
                subdivision_kind="letter",
            )


def _parse_eli_subdivisions(document: html.HtmlElement, builder: _ProvisionBuilder) -> bool:
    articles = [
        node
        for node in document.xpath("//*[contains(@class, 'eli-subdivision')]")
        if _is_top_level_article_id(node.get("id") or "")
    ]
    if not articles:
        return False
    chapter = None
    section = None
    seen_articles: set[str] = set()
    for node in document.iter():
        node_id = node.get("id") or ""
        if node_id.startswith("cpt_") and ".sct_" not in node_id:
            chapter, section = _add_markup_division(node, builder, kind="chapter", chapter=None)
        elif ".sct_" in node_id and node_id.startswith("cpt_"):
            _, section = _add_markup_division(node, builder, kind="section", chapter=chapter)
        elif node in articles:
            article_id = node.get("id") or ""
            if article_id in seen_articles:
                continue
            seen_articles.add(article_id)
            _handle_markup_article(
                node,
                builder,
                chapter=chapter,
                section=section,
                title_nodes=_article_title_nodes(node),
            )
    return bool(seen_articles)


def _parse_titled_articles(
    document: html.HtmlElement, builder: _ProvisionBuilder, *, title_class: str
) -> bool:
    titles = [
        node
        for node in document.xpath(f"//*[contains(@class, '{title_class}')]")
        if not QUOTED_TITLE_RE.match(collapse_inline(_html_text(node)))
    ]
    if not titles:
        return False
    body = document.find("body")
    if body is None:
        body = document
    children = [child for child in body if isinstance(child.tag, str)]
    # Flatten one level of wrappers if titles are not direct body children.
    if titles[0].getparent() is not body:
        children = list(_linear_nodes(body))

    chapter = None
    section = None
    index = 0
    found = 0
    while index < len(children):
        node = children[index]
        classes = set((node.get("class") or "").split())
        text = collapse_inline(_html_text(node))
        if "title-division-1" in classes or CHAPTER_RE.match(text):
            chapter, section = _add_markup_division(
                node, builder, kind="chapter", chapter=None, text=text
            )
            index += 1
            continue
        if "title-division-2" in classes and CHAPTER_RE.match(
            collapse_inline(_html_text(children[index - 1])) if index else ""
        ):
            index += 1
            continue
        if "title-division-2" in classes and section is None and chapter:
            # Chapter heading line, already consumed with the chapter title.
            index += 1
            continue
        if SECTION_RE.match(text) or ("title-division-1" in classes and SECTION_RE.match(text)):
            _, section = _add_markup_division(
                node, builder, kind="section", chapter=chapter, text=text
            )
            index += 1
            continue
        if title_class in classes and not QUOTED_TITLE_RE.match(text):
            block = [node]
            look = index + 1
            while look < len(children):
                nxt = children[look]
                nxt_classes = set((nxt.get("class") or "").split())
                nxt_text = collapse_inline(_html_text(nxt))
                if title_class in nxt_classes and not QUOTED_TITLE_RE.match(nxt_text):
                    break
                if CHAPTER_RE.match(nxt_text) or SECTION_RE.match(nxt_text):
                    break
                block.append(nxt)
                look += 1
            _handle_markup_article_block(block, builder, chapter=chapter, section=section)
            found += 1
            index = look
            continue
        index += 1
    return found > 0


def _parse_html_fallback(document: html.HtmlElement, builder: _ProvisionBuilder) -> bool:
    paragraphs = [
        collapse_inline(_html_text(node))
        for node in document.xpath("//p|//h1|//h2|//h3|//div")
        if collapse_inline(_html_text(node))
    ]
    # Prefer direct paragraph text to avoid duplicating nested containers.
    p_texts = [
        collapse_inline(_html_text(node))
        for node in document.xpath("//p")
        if collapse_inline(_html_text(node))
    ]
    lines = p_texts or paragraphs
    found = 0
    index = 0
    while index < len(lines):
        match = HTML_ARTICLE_RE.match(lines[index])
        if not match:
            index += 1
            continue
        number = match.group("number")
        heading = None
        body: list[str] = []
        look = index + 1
        if look < len(lines) and not HTML_ARTICLE_RE.match(lines[look]) and len(lines[look]) < 120:
            heading = lines[look]
            look += 1
        while look < len(lines) and not HTML_ARTICLE_RE.match(lines[look]):
            body.append(lines[look])
            look += 1
        article_key = provision_key(article=number)
        builder.add(
            key=article_key,
            level="article",
            number=number,
            label_display=lines[index],
            heading=heading,
            text=normalize_space("\n".join(body)) or heading or lines[index],
        )
        _add_text_paragraphs(body, builder, article=number, parent_key=article_key)
        found += 1
        index = look
    return found > 0


def _handle_markup_article(
    node: html.HtmlElement,
    builder: _ProvisionBuilder,
    *,
    chapter: str | None,
    section: str | None,
    title_nodes: list[Any],
) -> None:
    title = ""
    heading = None
    for title_node in title_nodes:
        classes = set((title_node.get("class") or "").split())
        text = collapse_inline(_html_text(title_node))
        if QUOTED_TITLE_RE.match(text):
            continue
        if "stitle-article-norm" in classes or "sti-art" in classes or "oj-sti-art" in classes:
            if heading is None:
                heading = text
        elif not title:
            title = text
    _handle_markup_article_block(
        [node],
        builder,
        chapter=chapter,
        section=section,
        title=title,
        heading=heading,
        root=node,
    )


def _handle_markup_article_block(
    block: list[Any],
    builder: _ProvisionBuilder,
    *,
    chapter: str | None,
    section: str | None,
    title: str | None = None,
    heading: str | None = None,
    root: Any | None = None,
) -> None:
    title_text = title or collapse_inline(_html_text(block[0]))
    match = ARTICLE_TITLE_RE.match(title_text)
    if not match:
        # Some titles include a trailing space or footnote marker.
        loose = re.search(r"(?:Article|Член)\s+(\d+[A-Za-zА-Яа-я]?)", title_text, re.IGNORECASE)
        if not loose:
            return
        number = loose.group(1)
    else:
        number = match.group("number")

    if heading is None:
        for node in block[1:3]:
            classes = set((node.get("class") or "").split())
            text = collapse_inline(_html_text(node))
            if "stitle-article-norm" in classes or "sti-art" in classes or "oj-sti-art" in classes:
                heading = text
                break
            if text and not _looks_like_paragraph_start(text) and len(text) < 160:
                heading = text
                break

    parent_key = None
    if section:
        parent_key = provision_key(chapter=chapter, section=section)
    elif chapter:
        parent_key = provision_key(chapter=chapter)
    article_key = provision_key(article=number)

    container = root if root is not None else None
    amending = container is not None and _is_amending_article(container)
    paragraphs = [] if amending else _extract_markup_paragraphs(container, block)
    body_text = normalize_space("\n".join(item["text"] for item in paragraphs if item["text"]))
    if not body_text:
        body_text = _article_body_text(container, block, title=title_text, heading=heading)

    builder.add(
        key=article_key,
        level="article",
        number=number,
        label_display=title_text,
        heading=heading,
        text=body_text or heading or title_text,
        parent_key=parent_key,
    )
    if paragraphs:
        for item in paragraphs:
            para_no = item["number"]
            para_key = provision_key(article=number, paragraph=para_no)
            builder.add(
                key=para_key,
                level="paragraph",
                number=para_no,
                label_display=_paragraph_label(para_no, builder.language, "paragraph"),
                text=item["text"],
                parent_key=article_key,
                subdivision_kind="paragraph",
            )
            for point in item.get("points", []):
                _add_markup_point(
                    builder,
                    article=number,
                    paragraph=para_no,
                    parent_key=para_key,
                    marker=point["marker"],
                    text=point["text"],
                )
    elif not amending:
        _add_text_paragraphs(body_text.split("\n"), builder, article=number, parent_key=article_key)


def _extract_markup_paragraphs(container: Any | None, block: list[Any]) -> list[dict[str, Any]]:
    paragraphs: list[dict[str, Any]] = []
    search_roots = [container] if container is not None else block
    for root in search_roots:
        for node in root.iter() if hasattr(root, "iter") else []:
            if not isinstance(getattr(node, "tag", None), str):
                continue
            if _inside_quoted_amendment(node, root):
                continue
            classes = set((node.get("class") or "").split())
            marker_nodes = [
                child
                for child in node
                if isinstance(getattr(child, "tag", None), str)
                and "no-parag" in (child.get("class") or "").split()
            ]
            text = collapse_inline(_html_text(node))
            node_id = node.get("id") or ""
            if marker_nodes:
                marker = collapse_inline(_html_text(marker_nodes[0])).rstrip(".")
                body = text
                marker_text = collapse_inline(_html_text(marker_nodes[0]))
                if body.startswith(marker_text):
                    body = body[len(marker_text) :].strip()
                paragraphs.append(
                    {
                        "number": marker or str(len(paragraphs) + 1),
                        "text": body or text,
                        "points": _extract_markup_points(node),
                    }
                )
            elif re.fullmatch(r"\d+[A-Za-z]?\.\d+", node_id):
                started = _leading_paragraph_number(text)
                number = started[0] if started else node_id.split(".")[-1].lstrip("0") or "0"
                remainder = started[1] if started else text
                paragraphs.append(
                    {
                        "number": number,
                        "text": remainder or text,
                        "points": _extract_markup_points(node),
                    }
                )
            elif classes & {"norm", "oj-normal", "normal"}:
                started = _leading_paragraph_number(text)
                parent = node.getparent()
                if started and (
                    parent is root or (parent is not None and parent.getparent() is root)
                ):
                    number, remainder = started
                    paragraphs.append(
                        {
                            "number": number,
                            "text": remainder or text,
                            "points": _extract_markup_points(
                                parent if parent is not None else node
                            ),
                        }
                    )
    if paragraphs:
        return _dedupe_paragraphs(paragraphs)

    # Sequential original OJ: paragraphs are numbered "1." in following nodes.
    texts = [collapse_inline(_html_text(node)) for node in block]
    current: dict[str, Any] | None = None
    collected: list[dict[str, Any]] = []
    for text in texts[1:]:
        started = _leading_paragraph_number(text)
        if started:
            if current:
                collected.append(current)
            number, remainder = started
            current = {"number": number, "text": remainder, "points": []}
            continue
        point = _leading_point(text)
        if point and current is not None:
            current["points"].append(point)
            current["text"] = normalize_space(current["text"] + "\n" + text)
            continue
        if current is not None:
            current["text"] = normalize_space(current["text"] + "\n" + text)
        elif text:
            # Unnumbered article body.
            pass
    if current:
        collected.append(current)
    return collected


def _extract_markup_points(node: Any) -> list[dict[str, str]]:
    points: list[dict[str, str]] = []
    for grid in node.xpath(".//*[contains(@class, 'grid-list')]"):
        marker = ""
        text = ""
        cols = [child for child in grid if isinstance(getattr(child, "tag", None), str)]
        if len(cols) >= 2:
            marker = collapse_inline(_html_text(cols[0]))
            text = collapse_inline(_html_text(cols[1]))
        else:
            blob = collapse_inline(_html_text(grid))
            point = _leading_point(blob)
            if point:
                points.append(point)
            continue
        if marker and text:
            points.append({"marker": marker, "text": text})
    if points:
        return points
    for table in node.xpath(".//table"):
        rows = table.xpath("./tr|./tbody/tr")
        for row in rows:
            cells = row.xpath("./td")
            if len(cells) < 2:
                continue
            marker = collapse_inline(_html_text(cells[0]))
            text = collapse_inline(_html_text(cells[1]))
            is_point = (
                _leading_point(marker + " " + text)
                or LETTER_NO_RE.match(marker)
                or POINT_NO_RE.match(marker)
            )
            if is_point:
                points.append({"marker": marker, "text": text})
    return points


def _add_markup_point(
    builder: _ProvisionBuilder,
    *,
    article: str,
    paragraph: str | None,
    parent_key: str,
    marker: str,
    text: str,
) -> None:
    marker_clean = collapse_inline(marker)
    point_match = POINT_NO_RE.match(marker_clean)
    letter_match = LETTER_NO_RE.match(marker_clean)
    if point_match:
        point = point_match.group("number")
        builder.add(
            key=provision_key(article=article, paragraph=paragraph, point=point),
            level="point",
            number=point,
            label_display=marker_clean,
            text=text,
            parent_key=parent_key,
            subdivision_kind="point",
        )
    elif letter_match:
        letter = letter_match.group("letter")
        builder.add(
            key=provision_key(article=article, paragraph=paragraph, letter=letter),
            level="letter",
            number=letter,
            label_display=marker_clean,
            text=text,
            parent_key=parent_key,
            subdivision_kind="letter",
        )


def _add_text_paragraphs(
    lines: Iterable[str],
    builder: _ProvisionBuilder,
    *,
    article: str,
    parent_key: str,
) -> None:
    current_para: str | None = None
    current_key: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer, current_para, current_key
        if current_para and current_key:
            builder.add(
                key=current_key,
                level="paragraph",
                number=current_para,
                label_display=_paragraph_label(current_para, builder.language, "paragraph"),
                text=normalize_space(" ".join(buffer)),
                parent_key=parent_key,
                subdivision_kind="paragraph",
            )
        buffer = []

    for raw in lines:
        text = collapse_inline(raw)
        if not text:
            continue
        started = _leading_paragraph_number(text)
        if started:
            flush()
            current_para, remainder = started
            current_key = provision_key(article=article, paragraph=current_para)
            buffer = [remainder] if remainder else []
            continue
        point = _leading_point(text)
        if point and current_key:
            _add_markup_point(
                builder,
                article=article,
                paragraph=current_para,
                parent_key=current_key,
                marker=point["marker"],
                text=point["text"],
            )
            continue
        if current_para:
            buffer.append(text)
    flush()


def _add_markup_division(
    node: Any,
    builder: _ProvisionBuilder,
    *,
    kind: str,
    chapter: str | None,
    text: str | None = None,
) -> tuple[str | None, str | None]:
    blob = text or collapse_inline(_html_text(node))
    heading = None
    if kind == "chapter":
        match = CHAPTER_RE.match(blob)
        # Chapter containers include heading text after the title.
        if match is None:
            title_nodes = node.xpath(".//*[contains(@class, 'title-division-1')]")
            if title_nodes:
                blob = collapse_inline(_html_text(title_nodes[0]))
                match = CHAPTER_RE.match(blob)
            heading_nodes = node.xpath(".//*[contains(@class, 'title-division-2')]")
            if heading_nodes:
                heading = collapse_inline(_html_text(heading_nodes[0]))
        if not match:
            return chapter, None
        number = match.group("number")
        builder.add(
            key=provision_key(chapter=number),
            level="chapter",
            number=number,
            label_display=blob,
            heading=heading,
            text=heading or blob,
        )
        return number, None
    match = SECTION_RE.match(blob)
    if match is None:
        title_nodes = node.xpath(".//*[contains(@class, 'title-division-1')]")
        if title_nodes:
            blob = collapse_inline(_html_text(title_nodes[0]))
            match = SECTION_RE.match(blob)
        heading_nodes = node.xpath(".//*[contains(@class, 'title-division-2')]")
        if heading_nodes:
            heading = collapse_inline(_html_text(heading_nodes[0]))
    if not match:
        return chapter, None
    number = match.group("number")
    builder.add(
        key=provision_key(chapter=chapter, section=number),
        level="section",
        number=number,
        label_display=blob,
        heading=heading,
        text=heading or blob,
        parent_key=provision_key(chapter=chapter) if chapter else None,
    )
    return chapter, number


def _article_title_nodes(node: Any) -> list[Any]:
    nodes = []
    for child in node:
        if not isinstance(getattr(child, "tag", None), str):
            continue
        classes = set((child.get("class") or "").split())
        if classes & {
            "title-article-norm",
            "stitle-article-norm",
            "oj-ti-art",
            "oj-sti-art",
            "ti-art",
            "sti-art",
        }:
            nodes.append(child)
        if "eli-title" in classes:
            for nested in child:
                if not isinstance(getattr(nested, "tag", None), str):
                    continue
                nested_classes = set((nested.get("class") or "").split())
                if nested_classes & {
                    "stitle-article-norm",
                    "oj-sti-art",
                    "sti-art",
                }:
                    nodes.append(nested)
    return nodes


def _article_body_text(
    container: Any | None,
    block: list[Any],
    *,
    title: str,
    heading: str | None,
) -> str:
    if container is not None:
        parts: list[str] = []
        for child in container:
            if not isinstance(getattr(child, "tag", None), str):
                continue
            classes = set((child.get("class") or "").split())
            text = collapse_inline(_html_text(child))
            if not text:
                continue
            if classes & {
                "title-article-norm",
                "stitle-article-norm",
                "oj-ti-art",
                "oj-sti-art",
                "ti-art",
                "sti-art",
                "eli-title",
            }:
                continue
            if text in {title, heading}:
                continue
            parts.append(text)
        return normalize_space("\n".join(parts))
    texts = [collapse_inline(_html_text(node)) for node in block[1:]]
    return normalize_space(
        "\n".join(
            text for text in texts if text and text != heading and not ARTICLE_TITLE_RE.match(text)
        )
    )


def _is_amending_article(node: Any) -> bool:
    titles = 0
    for child in node.iter():
        if not isinstance(getattr(child, "tag", None), str):
            continue
        classes = set((child.get("class") or "").split())
        if classes & {"title-article-norm", "oj-ti-art", "ti-art"}:
            titles += 1
            if titles > 1:
                return True
    return False


def _inside_quoted_amendment(node: Any, root: Any) -> bool:
    current = node
    while current is not None and current is not root:
        first = collapse_inline(_html_text(current))[:1]
        if first in {"„", '"', "«"}:
            return True
        current = current.getparent()
    return False


def _is_top_level_article_id(node_id: str) -> bool:
    return bool(re.fullmatch(r"art_\d+[A-Za-zА-Яа-я]?", node_id))


def _is_formex_sidecar(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered.endswith(".doc.xml")
        or lowered.endswith(".doc.fmx.xml")
        or lowered.endswith(".toc.fmx.xml")
        or ".toc." in lowered
    )


def _formex_member_rank(name: str) -> tuple[int, int, str]:
    lowered = name.lower()
    annex = 1 if "annex" in lowered or ".004" in lowered else 0
    return (annex, len(name), name)


def _looks_like_formex_act(payload: bytes) -> bool:
    head = payload[:400].upper()
    return b"<ACT" in head or b"<CONS.ACT" in head


def _inside_quotation(node: etree._Element) -> bool:
    current = node.getparent()
    while current is not None:
        if _local(current) in {"QUOT.S", "QUOT.START"}:
            return True
        current = current.getparent()
    return False


def _is_article_level_list(lst: etree._Element, root: etree._Element) -> bool:
    current = lst.getparent()
    while current is not None and current is not root:
        if _local(current) in {"ITEM", "QUOT.S", "ARTICLE"}:
            return False
        current = current.getparent()
    return not _inside_quotation(lst)


def _division_title(node: etree._Element) -> str:
    title = _child_local(node, "TITLE")
    if title is None:
        return ""
    ti = _child_local(title, "TI")
    return collapse_inline(_element_text(ti if ti is not None else title))


def _division_heading(node: etree._Element) -> str | None:
    title = _child_local(node, "TITLE")
    if title is None:
        return None
    sti = _child_local(title, "STI")
    if sti is None:
        return None
    heading = collapse_inline(_element_text(sti))
    return heading or None


def _formex_block_text(node: etree._Element) -> str:
    parts: list[str] = []
    if node.text and node.text.strip():
        parts.append(collapse_inline(node.text))
    for child in node:
        name = _local(child)
        if not name or name in {"NO.PARAG", "TI.ART", "STI.ART"}:
            if child.tail and child.tail.strip():
                parts.append(collapse_inline(child.tail))
            continue
        if name == "LIST":
            for item in child:
                if _local(item) != "ITEM":
                    continue
                marker, text = _formex_item_parts(item)
                parts.append(f"{marker} {text}".strip())
            if child.tail and child.tail.strip():
                parts.append(collapse_inline(child.tail))
            continue
        text = collapse_inline(_element_text(child))
        if text:
            parts.append(text)
        if child.tail and child.tail.strip():
            parts.append(collapse_inline(child.tail))
    if not parts:
        text = collapse_inline(_element_text(node))
        no_parag = _child_local(node, "NO.PARAG")
        if no_parag is not None:
            marker = collapse_inline(_element_text(no_parag))
            if text.startswith(marker):
                text = text[len(marker) :].strip()
        return text
    text = normalize_space("\n".join(parts))
    no_parag = _child_local(node, "NO.PARAG")
    if no_parag is not None:
        marker = collapse_inline(_element_text(no_parag))
        if text.startswith(marker):
            text = text[len(marker) :].strip()
    return text


def _formex_item_parts(item: etree._Element) -> tuple[str, str]:
    marker = ""
    text_parts: list[str] = []
    for node in item.iter():
        name = _local(node)
        if not name:
            continue
        if name == "NO.P" and not marker:
            marker = collapse_inline(_element_text(node))
        elif name == "TXT":
            text_parts.append(collapse_inline(_element_text(node)))
    text = normalize_space(" ".join(part for part in text_parts if part))
    if not text:
        blob = collapse_inline(_element_text(item))
        if marker and blob.startswith(marker):
            blob = blob[len(marker) :].strip()
        text = blob
    return marker, text


def _paragraph_number(parag: etree._Element, *, fallback: str) -> str:
    no_parag = _child_local(parag, "NO.PARAG")
    if no_parag is None:
        identifier = parag.get("IDENTIFIER") or ""
        if "." in identifier:
            tail = identifier.split(".")[-1].lstrip("0") or "0"
            return tail
        return fallback
    raw = collapse_inline(_element_text(no_parag)).rstrip(".")
    match = PARAG_NO_RE.match(raw)
    return match.group("number") if match else raw or fallback


def _article_number(title: str, identifier: str | None) -> str:
    match = re.search(r"(\d+[A-Za-zА-Яа-я]?)", title)
    if match:
        return match.group(1)
    if identifier:
        stripped = identifier.lstrip("0") or "0"
        return stripped
    raise EuParseError(f"cannot determine article number from {title!r}")


def _default_article_label(number: str, language: LanguageCode) -> str:
    return f"Article {number}" if language == "en" else f"Член {number}"


def _paragraph_label(number: str, language: LanguageCode, kind: str) -> str:
    if language == "en":
        return f"paragraph {number}"
    if kind == "alineya":
        return f"ал. {number}"
    return f"параграф {number}"


def _leading_paragraph_number(text: str) -> tuple[str, str] | None:
    match = re.match(r"^(?P<number>\d+[A-Za-zА-Яа-я]?)\.\s+(?P<rest>.*)$", text)
    if not match:
        return None
    return match.group("number"), match.group("rest")


def _leading_point(text: str) -> dict[str, str] | None:
    match = re.match(
        r"^(?P<marker>\(?[A-Za-zА-Яа-я0-9]+[.)]|\([A-Za-zА-Яа-я]\))\s+(?P<rest>.+)$",
        text,
    )
    if not match:
        return None
    return {"marker": match.group("marker"), "text": match.group("rest")}


def _looks_like_paragraph_start(text: str) -> bool:
    return bool(_leading_paragraph_number(text) or _leading_point(text))


def _dedupe_paragraphs(paragraphs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in paragraphs:
        key = item["number"]
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _linear_nodes(root: Any) -> Iterable[Any]:
    for node in root.iter():
        if isinstance(getattr(node, "tag", None), str) and node is not root:
            yield node


def _html_text(node: Any) -> str:
    if node is None:
        return ""
    return "".join(node.itertext())


def _element_text(node: etree._Element | None) -> str:
    if node is None or not isinstance(getattr(node, "tag", None), str):
        return ""
    return "".join(node.itertext())


def _local(node: etree._Element) -> str:
    if not isinstance(node.tag, str):
        return ""
    return etree.QName(node).localname


def _child_local(node: etree._Element, name: str) -> etree._Element | None:
    for child in node:
        if _local(child) == name:
            return child
    return None


def _first_local(node: etree._Element, name: str) -> etree._Element | None:
    for child in node.iter():
        if _local(child) == name:
            return child
    return None
