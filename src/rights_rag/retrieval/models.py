"""Shared retrieval records: chunks, queries, and ranked hits."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from rights_rag.constants import DomainId, Jurisdiction, LanguageCode

RetrievalMode = Literal["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_rerank"]
ChunkLevel = Literal["article", "paragraph", "point", "letter"]


class RetrievalChunk(BaseModel):
    """A searchable legal unit with breadcrumb metadata and parent-article linkage."""

    chunk_id: str
    provision_key: str
    parent_article_key: str
    parent_article_text: str
    parent_article_heading: str | None = None
    document_slug: str
    act_title: str
    act_title_bg: str
    act_title_en: str | None = None
    celex: str | None = None
    jurisdiction: Jurisdiction
    document_type: str
    language: LanguageCode
    version_label: str
    version_date: date | None = None
    effective_from: date | None = None
    valid_to: date | None = None
    is_in_force: bool = True
    domains: list[str] = Field(default_factory=list)
    chapter: str | None = None
    chapter_heading: str | None = None
    section: str | None = None
    section_heading: str | None = None
    article: str
    paragraph: str | None = None
    point: str | None = None
    letter: str | None = None
    subdivision_kind: str | None = None
    level: ChunkLevel = "paragraph"
    breadcrumb: str
    heading: str | None = None
    text: str
    text_for_embedding: str
    text_for_lexical: str
    source_url: str | None = None

    def citation_label(self) -> str:
        bits = [self.act_title, self.breadcrumb]
        if self.version_label:
            bits.append(self.version_label)
        return " | ".join(part for part in bits if part)

    def metadata(self) -> dict[str, Any]:
        return {
            "document_slug": self.document_slug,
            "celex": self.celex,
            "language": self.language,
            "version_label": self.version_label,
            "version_date": self.version_date.isoformat() if self.version_date else None,
            "effective_from": self.effective_from.isoformat() if self.effective_from else None,
            "is_in_force": self.is_in_force,
            "domains": list(self.domains),
            "chapter": self.chapter,
            "section": self.section,
            "article": self.article,
            "paragraph": self.paragraph,
            "point": self.point,
            "letter": self.letter,
            "parent_article_key": self.parent_article_key,
            "breadcrumb": self.breadcrumb,
        }


class SearchQuery(BaseModel):
    """A retrieval request after language and filter normalisation."""

    text: str = Field(min_length=1)
    language: LanguageCode | None = None
    domain: DomainId | None = None
    jurisdiction: Jurisdiction | None = None
    as_of: date | None = None
    in_force_only: bool = True
    top_k: int = Field(default=10, ge=1, le=50)
    mode: RetrievalMode = "hybrid_rrf"
    expand_parent: bool = True
    candidate_k: int = Field(default=40, ge=1, le=200)


class SearchHit(BaseModel):
    """One ranked retrieval result, optionally expanded to the parent article."""

    chunk: RetrievalChunk
    score: float
    rank: int
    lexical_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    parent_text: str | None = None
    matched_text: str

    @property
    def article(self) -> str:
        return self.chunk.article

    @property
    def document_slug(self) -> str:
        return self.chunk.document_slug
