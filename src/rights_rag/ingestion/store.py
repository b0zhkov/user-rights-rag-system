"""Persistence backends for parsed legal documents."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from rights_rag.db.models import Document, DocumentVersion, Provision, ProvisionReference
from rights_rag.ingestion.models import ParsedDocument, ParsedProvision, ParsedReference


@dataclass
class LoadStats:
    documents_upserted: int = 0
    versions_written: int = 0
    versions_unchanged: int = 0
    provisions_written: int = 0
    references_written: int = 0
    skipped: list[str] = field(default_factory=list)

    def merge(self, other: LoadStats) -> None:
        self.documents_upserted += other.documents_upserted
        self.versions_written += other.versions_written
        self.versions_unchanged += other.versions_unchanged
        self.provisions_written += other.provisions_written
        self.references_written += other.references_written
        self.skipped.extend(other.skipped)


class LegalStore(Protocol):
    def load_document(self, parsed: ParsedDocument) -> LoadStats: ...


class InMemoryLegalStore:
    """Offline store used by dry-run inspection and unit tests."""

    def __init__(self) -> None:
        self.documents: dict[str, dict[str, object]] = {}
        self.versions: dict[tuple[str, str, str], dict[str, object]] = {}
        self.provisions: dict[tuple[str, str, str], list[ParsedProvision]] = {}
        self.references: dict[tuple[str, str, str], list[tuple[str, ParsedReference]]] = {}

    def load_document(self, parsed: ParsedDocument) -> LoadStats:
        stats = LoadStats()
        self.documents[parsed.document_slug] = {
            "slug": parsed.document_slug,
            "jurisdiction": parsed.jurisdiction,
            "document_type": parsed.document_type,
            "celex": parsed.celex,
            "title_bg": parsed.title_bg,
            "title_en": parsed.title_en,
            "domains": list(parsed.domains),
        }
        stats.documents_upserted = 1
        version_key = (parsed.document_slug, parsed.version_label, parsed.language)
        existing = self.versions.get(version_key)
        if existing and existing.get("sha256") == parsed.sha256:
            stats.versions_unchanged = 1
            return stats

        if parsed.is_in_force:
            for key, version in self.versions.items():
                same_document = key[0] == parsed.document_slug and key[2] == parsed.language
                if same_document and key != version_key:
                    version["is_in_force"] = False
                    if version.get("valid_to") is None and parsed.valid_from is not None:
                        version["valid_to"] = parsed.valid_from.isoformat()

        self.versions[version_key] = {
            "version_label": parsed.version_label,
            "language": parsed.language,
            "sha256": parsed.sha256,
            "is_in_force": parsed.is_in_force,
            "valid_from": parsed.valid_from.isoformat() if parsed.valid_from else None,
            "valid_to": None,
            "source_url": parsed.source_url,
            "content_format": parsed.content_format,
        }
        self.provisions[version_key] = list(parsed.provisions)
        resolved = resolve_references(parsed.provisions)
        self.references[version_key] = resolved
        stats.versions_written = 1
        stats.provisions_written = len(parsed.provisions)
        stats.references_written = len(resolved)
        return stats


class PostgresLegalStore:
    """Idempotent PostgreSQL upsert for documents, versions, provisions, and references."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def load_document(self, parsed: ParsedDocument) -> LoadStats:
        stats = LoadStats()
        document = self._upsert_document(parsed)
        stats.documents_upserted = 1
        version = self.session.scalar(
            select(DocumentVersion).where(
                DocumentVersion.document_id == document.id,
                DocumentVersion.version_label == parsed.version_label,
                DocumentVersion.language == parsed.language,
            )
        )
        if version is not None and version.sha256 == parsed.sha256:
            stats.versions_unchanged = 1
            return stats

        if parsed.is_in_force:
            self._retire_previous_versions(document.id, parsed)

        if version is None:
            version = DocumentVersion(
                document_id=document.id,
                version_label=parsed.version_label,
                language=parsed.language,
                valid_from=parsed.valid_from,
                is_in_force=parsed.is_in_force,
                applies_from_note=parsed.applies_from_note,
                source_url=parsed.source_url,
                retrieved_at=parsed.retrieved_at,
                sha256=parsed.sha256,
                content_format=parsed.content_format,
                storage_path=parsed.storage_path,
            )
            self.session.add(version)
            self.session.flush()
        else:
            self.session.execute(delete(Provision).where(Provision.version_id == version.id))
            version.valid_from = parsed.valid_from
            version.is_in_force = parsed.is_in_force
            version.applies_from_note = parsed.applies_from_note
            version.source_url = parsed.source_url
            version.retrieved_at = parsed.retrieved_at
            version.sha256 = parsed.sha256
            version.content_format = parsed.content_format
            version.storage_path = parsed.storage_path
            self.session.flush()

        key_to_id = self._insert_provisions(version.id, parsed)
        stats.references_written = self._insert_references(parsed, key_to_id, document.id)
        stats.versions_written = 1
        stats.provisions_written = len(parsed.provisions)
        return stats

    def _upsert_document(self, parsed: ParsedDocument) -> Document:
        document = self.session.scalar(
            select(Document).where(Document.slug == parsed.document_slug)
        )
        if document is None:
            document = Document(
                slug=parsed.document_slug,
                jurisdiction=parsed.jurisdiction,
                document_type=parsed.document_type,
                celex=parsed.celex,
                title_bg=parsed.title_bg,
                title_en=parsed.title_en,
                domains=list(parsed.domains),
            )
            self.session.add(document)
            self.session.flush()
            return document
        document.jurisdiction = parsed.jurisdiction
        document.document_type = parsed.document_type
        document.celex = parsed.celex
        document.title_bg = parsed.title_bg
        document.title_en = parsed.title_en
        document.domains = list(parsed.domains)
        self.session.flush()
        return document

    def _retire_previous_versions(self, document_id: uuid.UUID, parsed: ParsedDocument) -> None:
        previous = self.session.scalars(
            select(DocumentVersion).where(
                DocumentVersion.document_id == document_id,
                DocumentVersion.language == parsed.language,
                DocumentVersion.version_label != parsed.version_label,
                DocumentVersion.is_in_force.is_(True),
            )
        )
        for version in previous:
            version.is_in_force = False
            if version.valid_to is None and parsed.valid_from is not None:
                version.valid_to = parsed.valid_from

    def _insert_provisions(
        self, version_id: uuid.UUID, parsed: ParsedDocument
    ) -> dict[str, uuid.UUID]:
        key_to_id: dict[str, uuid.UUID] = {}
        for item in parsed.provisions:
            provision = Provision(
                version_id=version_id,
                language=parsed.language,
                level=item.level,
                number=item.number,
                label_display=item.label_display,
                parent_id=key_to_id.get(item.parent_key) if item.parent_key else None,
                heading=item.heading,
                text=item.text,
                amendment_notes=item.amendment_notes,
                subdivision_kind=item.subdivision_kind,
                ordinal=item.ordinal,
            )
            self.session.add(provision)
            self.session.flush()
            key_to_id[item.key] = provision.id
        return key_to_id

    def _insert_references(
        self,
        parsed: ParsedDocument,
        key_to_id: dict[str, uuid.UUID],
        document_id: uuid.UUID,
    ) -> int:
        written = 0
        provisions_by_key = {item.key: item for item in parsed.provisions}
        for from_key, reference in resolve_references(parsed.provisions):
            from_id = key_to_id.get(from_key)
            if from_id is None:
                continue
            resolved_key = resolve_reference_key(reference, provisions_by_key.get(from_key))
            self.session.add(
                ProvisionReference(
                    from_provision_id=from_id,
                    to_document_id=document_id,
                    to_label=reference.to_label,
                    resolved_id=key_to_id.get(resolved_key) if resolved_key else None,
                )
            )
            written += 1
        self.session.flush()
        return written


def resolve_references(
    provisions: Iterable[ParsedProvision],
) -> list[tuple[str, ParsedReference]]:
    items = list(provisions)
    by_key = {item.key: item for item in items}
    resolved: list[tuple[str, ParsedReference]] = []
    for item in items:
        for reference in item.references:
            resolved.append((item.key, reference))
            _ = resolve_reference_key(reference, by_key.get(item.key))
    return resolved


def resolve_reference_key(reference: ParsedReference, source: ParsedProvision | None) -> str | None:
    article = reference.article
    paragraph = reference.paragraph
    if article is None and paragraph and source is not None:
        article = _article_from_key(source.key)
    if not article:
        return None
    if reference.letter and paragraph:
        return f"art.{article}/para.{paragraph}/let.{reference.letter}"
    if reference.point and paragraph:
        return f"art.{article}/para.{paragraph}/pt.{reference.point}"
    if paragraph:
        return f"art.{article}/para.{paragraph}"
    return f"art.{article}"


def _article_from_key(key: str) -> str | None:
    for part in key.split("/"):
        if part.startswith("art."):
            return part.removeprefix("art.")
    return None


def write_jsonl(documents: Iterable[ParsedDocument], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            for record in document.to_jsonl_records():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count


def utcnow() -> datetime:
    return datetime.now(UTC)
