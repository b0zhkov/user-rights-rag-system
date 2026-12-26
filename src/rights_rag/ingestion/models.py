"""Intermediate parsed-document format shared by EU and Bulgarian parsers."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from rights_rag.constants import Jurisdiction, LanguageCode

ProvisionLevel = Literal["chapter", "section", "article", "paragraph", "point", "letter"]
SubdivisionKind = Literal["alineya", "paragraph", "point", "letter"]
ContentFormat = Literal["formex", "xhtml", "html", "pdf", "docx", "text"]


class ParsedReference(BaseModel):
    """A cross-reference extracted from provision text."""

    to_label: str
    article: str | None = None
    paragraph: str | None = None
    point: str | None = None
    letter: str | None = None
    target_hint: str | None = None


class ParsedProvision(BaseModel):
    """One node in the legal hierarchy."""

    key: str
    level: ProvisionLevel
    number: str | None = None
    label_display: str
    parent_key: str | None = None
    heading: str | None = None
    text: str
    amendment_notes: str | None = None
    subdivision_kind: SubdivisionKind | None = None
    ordinal: int = 0
    language: LanguageCode
    references: list[ParsedReference] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    """A parsed language version ready for JSONL export or database upsert."""

    document_slug: str
    jurisdiction: Jurisdiction
    document_type: Literal["regulation", "directive", "law", "code"]
    celex: str | None = None
    title_bg: str
    title_en: str | None = None
    domains: list[str] = Field(default_factory=list)
    version_label: str
    language: LanguageCode
    valid_from: date | None = None
    is_in_force: bool = True
    applies_from_note: str | None = None
    source_url: str
    retrieved_at: datetime
    sha256: str
    content_format: ContentFormat
    storage_path: str | None = None
    provisions: list[ParsedProvision] = Field(default_factory=list)

    def article_count(self) -> int:
        return sum(1 for provision in self.provisions if provision.level == "article")

    def to_jsonl_records(self) -> list[dict[str, Any]]:
        header = self.model_dump(mode="json", exclude={"provisions"})
        header["record_type"] = "document"
        header["article_count"] = self.article_count()
        header["provision_count"] = len(self.provisions)
        records: list[dict[str, Any]] = [header]
        for provision in self.provisions:
            payload = provision.model_dump(mode="json")
            payload["record_type"] = "provision"
            payload["document_slug"] = self.document_slug
            payload["version_label"] = self.version_label
            records.append(payload)
        return records
