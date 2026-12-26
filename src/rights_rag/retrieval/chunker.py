"""Structure-aware chunking of parsed legal provisions.

The searchable child unit is an алинея (Bulgarian statutes) or a paragraph
(EU acts). Long subdivisions are split by point or letter, but each piece
keeps the parent article key so retrieval can expand back to the full article.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from rights_rag.ingestion.models import ParsedDocument, ParsedProvision
from rights_rag.retrieval.models import ChunkLevel, RetrievalChunk

LONG_SUBDIVISION_CHARS = 900


def chunk_documents(documents: Iterable[ParsedDocument]) -> list[RetrievalChunk]:
    chunks: list[RetrievalChunk] = []
    for document in documents:
        chunks.extend(chunk_document(document))
    return chunks


def chunk_document(document: ParsedDocument) -> list[RetrievalChunk]:
    """Chunk one parsed language version by article and paragraph."""

    by_key = {item.key: item for item in document.provisions}
    children: dict[str | None, list[ParsedProvision]] = {}
    for item in document.provisions:
        children.setdefault(item.parent_key, []).append(item)
    for group in children.values():
        group.sort(key=lambda item: item.ordinal)

    chunks: list[RetrievalChunk] = []
    articles = [item for item in document.provisions if item.level == "article"]
    articles.sort(key=lambda item: item.ordinal)
    for article in articles:
        chunks.extend(_chunk_article(document, article, by_key, children))
    return chunks


def _chunk_article(
    document: ParsedDocument,
    article: ParsedProvision,
    by_key: dict[str, ParsedProvision],
    children: dict[str | None, list[ParsedProvision]],
) -> list[RetrievalChunk]:
    chapter, section = _ancestors(article, by_key)
    paragraphs = [item for item in children.get(article.key, []) if item.level == "paragraph"]
    if not paragraphs:
        points = [
            item for item in children.get(article.key, []) if item.level in {"point", "letter"}
        ]
        if points and len(article.text) > LONG_SUBDIVISION_CHARS:
            return [
                _make_chunk(
                    document,
                    article=article,
                    unit=point,
                    chapter=chapter,
                    section=section,
                    paragraph=None,
                )
                for point in points
            ]
        return [
            _make_chunk(
                document,
                article=article,
                unit=article,
                chapter=chapter,
                section=section,
                paragraph=None,
            )
        ]

    chunks: list[RetrievalChunk] = []
    for paragraph in paragraphs:
        nested = [
            item for item in children.get(paragraph.key, []) if item.level in {"point", "letter"}
        ]
        if nested and len(paragraph.text) > LONG_SUBDIVISION_CHARS:
            for nested_item in nested:
                chunks.append(
                    _make_chunk(
                        document,
                        article=article,
                        unit=nested_item,
                        chapter=chapter,
                        section=section,
                        paragraph=paragraph,
                    )
                )
            continue
        chunks.append(
            _make_chunk(
                document,
                article=article,
                unit=paragraph,
                chapter=chapter,
                section=section,
                paragraph=paragraph,
            )
        )
    return chunks


def _make_chunk(
    document: ParsedDocument,
    *,
    article: ParsedProvision,
    unit: ParsedProvision,
    chapter: ParsedProvision | None,
    section: ParsedProvision | None,
    paragraph: ParsedProvision | None,
) -> RetrievalChunk:
    point = unit.number if unit.level == "point" else None
    letter = unit.number if unit.level == "letter" else None
    if unit.level == "letter" and unit.parent_key:
        parent_bits = unit.parent_key.split("/")
        for bit in parent_bits:
            if bit.startswith("pt."):
                point = bit.removeprefix("pt.")
    paragraph_number = paragraph.number if paragraph is not None else None
    if unit.level == "paragraph":
        paragraph_number = unit.number
    level: ChunkLevel = (
        unit.level if unit.level in {"article", "paragraph", "point", "letter"} else "paragraph"
    )

    breadcrumb = build_breadcrumb(
        document,
        chapter=chapter,
        section=section,
        article=article,
        paragraph=paragraph_number,
        point=point,
        letter=letter,
        subdivision_kind=(paragraph.subdivision_kind if paragraph is not None else None)
        or unit.subdivision_kind,
    )
    heading = article.heading
    body = unit.text.strip() or article.text.strip()
    embedding_parts = [breadcrumb]
    if heading:
        embedding_parts.append(heading)
    embedding_parts.append(body)
    lexical_parts = [
        document.title_bg,
        document.title_en or "",
        document.celex or "",
        article.label_display,
        heading or "",
        unit.label_display,
        body,
        article.text,
    ]
    act_title = _act_title(document)
    chunk_id = f"{document.document_slug}|{document.version_label}|{document.language}|{unit.key}"
    return RetrievalChunk(
        chunk_id=chunk_id,
        provision_key=unit.key,
        parent_article_key=article.key,
        parent_article_text=article.text,
        parent_article_heading=article.heading,
        document_slug=document.document_slug,
        act_title=act_title,
        act_title_bg=document.title_bg,
        act_title_en=document.title_en,
        celex=document.celex,
        jurisdiction=document.jurisdiction,
        document_type=document.document_type,
        language=document.language,
        version_label=document.version_label,
        version_date=document.valid_from,
        effective_from=document.valid_from,
        valid_to=None,
        is_in_force=document.is_in_force,
        domains=list(document.domains),
        chapter=chapter.number if chapter is not None else None,
        chapter_heading=chapter.heading if chapter is not None else None,
        section=section.number if section is not None else None,
        section_heading=section.heading if section is not None else None,
        article=article.number or article.key.removeprefix("art."),
        paragraph=paragraph_number,
        point=point,
        letter=letter,
        subdivision_kind=(paragraph.subdivision_kind if paragraph is not None else None)
        or unit.subdivision_kind,
        level=level,
        breadcrumb=breadcrumb,
        heading=heading,
        text=body,
        text_for_embedding="\n".join(part for part in embedding_parts if part),
        text_for_lexical=" ".join(part for part in lexical_parts if part),
        source_url=document.source_url,
    )


def build_breadcrumb(
    document: ParsedDocument,
    *,
    chapter: ParsedProvision | None,
    section: ParsedProvision | None,
    article: ParsedProvision,
    paragraph: str | None,
    point: str | None,
    letter: str | None,
    subdivision_kind: str | None,
) -> str:
    title = _short_title(document)
    parts = [title]
    if chapter is not None:
        parts.append(_chapter_label(chapter, document))
    if section is not None:
        parts.append(_section_label(section, document))
    parts.append(_article_label(article, document))
    if paragraph:
        parts.append(_paragraph_label(paragraph, document, subdivision_kind))
    if point:
        parts.append(_point_label(point, document))
    if letter:
        parts.append(_letter_label(letter, document))
    return " › ".join(parts)


def expand_to_parent_article(chunk: RetrievalChunk) -> str:
    """Return the parent article text used after a fine-grained match."""

    heading = chunk.parent_article_heading
    body = chunk.parent_article_text.strip()
    if heading and heading not in body:
        return f"{heading}\n{body}".strip()
    return body


def _ancestors(
    article: ParsedProvision, by_key: dict[str, ParsedProvision]
) -> tuple[ParsedProvision | None, ParsedProvision | None]:
    chapter = None
    section = None
    current_key = article.parent_key
    seen: set[str] = set()
    while current_key and current_key not in seen:
        seen.add(current_key)
        node = by_key.get(current_key)
        if node is None:
            break
        if node.level == "section":
            section = node
        elif node.level == "chapter":
            chapter = node
        current_key = node.parent_key
    if section is not None and chapter is None and section.parent_key:
        parent = by_key.get(section.parent_key)
        if parent is not None and parent.level == "chapter":
            chapter = parent
    return chapter, section


def _act_title(document: ParsedDocument) -> str:
    if document.language == "en" and document.title_en:
        return document.title_en
    return document.title_bg


def _short_title(document: ParsedDocument) -> str:
    slug_titles = {
        "eu-reg-gdpr": "GDPR",
        "eu-reg-261-2004": "Reg. 261/2004",
        "eu-reg-2026-2202": "Reg. 2026/2202",
        "eu-dir-2011-83": "Dir. 2011/83/EU",
        "eu-dir-2019-771": "Dir. 2019/771",
        "bg-zzp": "ЗЗП",
        "bg-digital-content-sale": "ЗПЦСЦУП",
        "bg-zzld": "ЗЗЛД",
        "bg-labour-code": "КТ",
        "bg-civil-aviation": "ЗГВ",
    }
    if document.document_slug in slug_titles:
        return slug_titles[document.document_slug]
    return _act_title(document)


def _chapter_label(chapter: ParsedProvision, document: ParsedDocument) -> str:
    number = chapter.number or chapter.label_display
    if document.language == "en":
        return f"Chapter {number}"
    if document.jurisdiction == "BG":
        return f"Глава {number}"
    return f"Глава {number}"


def _section_label(section: ParsedProvision, document: ParsedDocument) -> str:
    number = section.number or section.label_display
    if document.language == "en":
        return f"Section {number}"
    return f"Раздел {number}"


def _article_label(article: ParsedProvision, document: ParsedDocument) -> str:
    number = article.number or ""
    if document.language == "en":
        return f"Article {number}"
    if document.jurisdiction == "BG":
        return f"Чл. {number}"
    return f"Член {number}"


def _paragraph_label(paragraph: str, document: ParsedDocument, subdivision_kind: str | None) -> str:
    if document.language == "en":
        return f"para {paragraph}"
    if subdivision_kind == "alineya" or document.jurisdiction == "BG":
        return f"ал. {paragraph}"
    return f"параграф {paragraph}"


def _point_label(point: str, document: ParsedDocument) -> str:
    if document.language == "en":
        return f"point {point}"
    return f"т. {point}"


def _letter_label(letter: str, document: ParsedDocument) -> str:
    if document.language == "en":
        return f"letter {letter}"
    return f"буква {letter}"


def chunks_by_parent(chunks: Sequence[RetrievalChunk]) -> dict[str, list[RetrievalChunk]]:
    grouped: dict[str, list[RetrievalChunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.parent_article_key, []).append(chunk)
    return grouped
