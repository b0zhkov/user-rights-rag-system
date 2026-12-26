"""Idempotent ingestion pipeline for EU CELLAR acts and local Bulgarian files."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from rights_rag.config import get_settings
from rights_rag.ingestion.bg_parser import parse_bg_file
from rights_rag.ingestion.cellar import (
    CellarClient,
    CellarError,
    cellar_client_from_registry,
    original_celex_from_consolidated,
)
from rights_rag.ingestion.eu_parser import parse_eu_payload
from rights_rag.ingestion.models import ParsedDocument
from rights_rag.ingestion.store import (
    InMemoryLegalStore,
    LegalStore,
    LoadStats,
    PostgresLegalStore,
    write_jsonl,
)
from rights_rag.schemas.sources import RegistryDocument, SourceRegistry
from rights_rag.sources.loader import load_source_registry

BG_SUFFIXES = {".pdf", ".docx", ".txt"}


class IngestError(RuntimeError):
    """Raised when ingestion cannot complete."""


@dataclass
class IngestResult:
    documents: list[ParsedDocument] = field(default_factory=list)
    stats: LoadStats = field(default_factory=LoadStats)
    errors: list[str] = field(default_factory=list)
    jsonl_path: Path | None = None
    jsonl_records: int = 0


def ingest(
    *,
    scope: str = "all",
    dry_run: bool = False,
    jsonl_path: Path | None = None,
    refresh: bool = False,
    celex_filter: set[str] | None = None,
    bg_files: dict[str, Path] | None = None,
    raw_root: Path | None = None,
    store: LegalStore | None = None,
    registry: SourceRegistry | None = None,
    cellar_client: CellarClient | None = None,
) -> IngestResult:
    registry = registry or load_source_registry()
    settings = get_settings()
    raw_root = Path(raw_root or settings.raw_data_path)
    result = IngestResult()
    parsed_documents: list[ParsedDocument] = []

    if scope in {"all", "eu"}:
        parsed_documents.extend(
            _ingest_eu(
                registry,
                raw_root=raw_root,
                refresh=refresh,
                celex_filter=celex_filter,
                cellar_client=cellar_client,
                errors=result.errors,
            )
        )
    if scope in {"all", "bg"}:
        parsed_documents.extend(
            _ingest_bg(
                registry,
                raw_root=raw_root,
                bg_files=bg_files or {},
                errors=result.errors,
            )
        )

    result.documents = parsed_documents
    if jsonl_path is not None:
        result.jsonl_path = jsonl_path
        result.jsonl_records = write_jsonl(parsed_documents, jsonl_path)

    if dry_run:
        memory = store if isinstance(store, InMemoryLegalStore) else InMemoryLegalStore()
        for document in parsed_documents:
            result.stats.merge(memory.load_document(document))
        return result

    if store is None:
        raise IngestError(
            "database store is required unless --dry-run is set; "
            "use --dry-run or --jsonl to inspect parsing without PostgreSQL"
        )
    for document in parsed_documents:
        result.stats.merge(store.load_document(document))
    return result


def _ingest_eu(
    registry: SourceRegistry,
    *,
    raw_root: Path,
    refresh: bool,
    celex_filter: set[str] | None,
    cellar_client: CellarClient | None,
    errors: list[str],
) -> list[ParsedDocument]:
    owns_client = cellar_client is None
    client = cellar_client or cellar_client_from_registry(registry, raw_root=raw_root)
    parsed: list[ParsedDocument] = []
    try:
        for document in registry.documents:
            if document.jurisdiction != "EU":
                continue
            versions = document.versions or []
            for version in versions:
                celex = version.celex or document.celex
                if not celex:
                    continue
                allowed = celex_filter is None or celex in celex_filter
                allowed = allowed or (
                    document.celex is not None and document.celex in (celex_filter or set())
                )
                if not allowed:
                    continue
                for language in document.languages:
                    fallback_note = None
                    try:
                        fetched = client.fetch_act(celex, language, refresh=refresh)
                        source_celex = celex
                    except CellarError as exc:
                        fallback = original_celex_from_consolidated(celex)
                        if fallback is None:
                            errors.append(f"{celex} [{language}]: {exc}")
                            continue
                        try:
                            fetched = client.fetch_act(fallback, language, refresh=refresh)
                            source_celex = fallback
                            fallback_note = (
                                f"CELLAR has no {language} stream for {celex}; "
                                f"text taken from original act {fallback}."
                            )
                            errors.append(f"{celex} [{language}]: {fallback_note}")
                        except CellarError as fallback_exc:
                            errors.append(f"{celex} [{language}]: {exc}; fallback: {fallback_exc}")
                            continue
                    try:
                        parsed.append(
                            parse_eu_payload(
                                fetched.payload,
                                language=language,
                                document_slug=document.id,
                                document_type=document.document_type,
                                celex=celex,
                                version_label=version.version_label,
                                title_bg=document.title_bg,
                                title_en=document.title_en,
                                domains=list(document.domains),
                                source_url=client.resource_url(source_celex),
                                retrieved_at=fetched.retrieved_at,
                                valid_from=version.valid_from,
                                is_in_force=version.in_force,
                                applies_from_note=_applies_note(
                                    version.applies_from,
                                    " ".join(
                                        part for part in [version.notes, fallback_note] if part
                                    ),
                                ),
                                content_format=fetched.content_format,
                                storage_path=str(fetched.storage_path),
                                sha256=fetched.sha256,
                            )
                        )
                    except ValueError as exc:
                        errors.append(f"{celex} [{language}]: {exc}")
    finally:
        if owns_client:
            client.close()
    return parsed


def _ingest_bg(
    registry: SourceRegistry,
    *,
    raw_root: Path,
    bg_files: dict[str, Path],
    errors: list[str],
) -> list[ParsedDocument]:
    parsed: list[ParsedDocument] = []
    sources_by_id = {source.id: source for source in registry.sources}
    for document in registry.documents:
        if document.jurisdiction != "BG":
            continue
        path = bg_files.get(document.id) or _discover_bg_file(raw_root, document)
        if path is None:
            errors.append(
                f"{document.id}: no local PDF/DOCX/TXT found under {raw_root / 'bg' / document.id}"
            )
            continue
        _assert_not_lex_bg(path, document, sources_by_id)
        try:
            parsed.append(
                parse_bg_file(
                    path,
                    document_slug=document.id,
                    document_type=document.document_type,
                    title_bg=document.title_bg,
                    title_en=document.title_en,
                    domains=list(document.domains),
                    version_label=_bg_version_label(path),
                    source_url=_bg_source_url(document, sources_by_id),
                    retrieved_at=_mtime(path),
                    valid_from=None,
                    is_in_force=True,
                )
            )
        except ValueError as exc:
            errors.append(f"{document.id}: {exc}")
    return parsed


def _discover_bg_file(raw_root: Path, document: RegistryDocument) -> Path | None:
    directory = raw_root / "bg" / document.id
    if not directory.is_dir():
        return None
    candidates = sorted(path for path in directory.iterdir() if path.suffix.lower() in BG_SUFFIXES)
    return candidates[0] if candidates else None


def _assert_not_lex_bg(
    path: Path, document: RegistryDocument, sources_by_id: dict[str, object]
) -> None:
    blob = f"{path} {document.notes or ''}".lower()
    if "lex.bg" in blob:
        raise IngestError("refusing to ingest lex.bg content; use official sources only")
    for source_id in document.source_ids:
        source = sources_by_id.get(source_id)
        homepage = getattr(source, "homepage", "")
        if "lex.bg" in str(homepage).lower() and getattr(source, "fetch_method", "") != (
            "manual_verification_only"
        ):
            raise IngestError("lex.bg must not be used as an automated ingestion source")


def _bg_source_url(document: RegistryDocument, sources_by_id: dict[str, object]) -> str:
    for source_id in document.source_ids:
        source = sources_by_id.get(source_id)
        if source is None:
            continue
        if getattr(source, "fetch_method", "") == "manual_verification_only":
            continue
        urls = getattr(source, "urls", {})
        if urls:
            return next(iter(urls.values()))
        homepage = getattr(source, "homepage", "")
        if homepage:
            return str(homepage)
    return f"local://{document.id}"


def _bg_version_label(path: Path) -> str:
    return f"{path.stem}-{_mtime(path).date().isoformat()}"


def _mtime(path: Path):
    from datetime import UTC, datetime

    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def _applies_note(applies_from: date | None, notes: str | None) -> str | None:
    parts = []
    if applies_from:
        parts.append(f"Applies from {applies_from.isoformat()}.")
    if notes:
        parts.append(notes)
    return " ".join(parts) if parts else None


def postgres_store_from_session(session) -> PostgresLegalStore:
    return PostgresLegalStore(session)


def load_parsed_documents(store: LegalStore, documents: Iterable[ParsedDocument]) -> LoadStats:
    stats = LoadStats()
    for document in documents:
        stats.merge(store.load_document(document))
    return stats
