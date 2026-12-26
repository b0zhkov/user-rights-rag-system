"""Idempotent loader and dry-run ingestion tests."""

from datetime import UTC, datetime
from pathlib import Path

from rights_rag.ingestion.bg_parser import parse_bg_text
from rights_rag.ingestion.eu_parser import parse_eu_payload
from rights_rag.ingestion.loader import ingest, load_parsed_documents
from rights_rag.ingestion.store import InMemoryLegalStore

FIXTURES = Path(__file__).parent / "fixtures"


def _gdpr_document(payload: bytes | None = None):
    return parse_eu_payload(
        payload or (FIXTURES / "eu" / "gdpr_excerpt_bg.formex.xml").read_bytes(),
        language="bg",
        document_slug="eu-reg-gdpr",
        document_type="regulation",
        celex="32016R0679",
        version_label="32016R0679",
        title_bg="GDPR",
        title_en="GDPR",
        domains=["personal_data"],
        source_url="http://publications.europa.eu/resource/celex/32016R0679",
        retrieved_at=datetime.now(UTC),
        valid_from=None,
        is_in_force=True,
    )


def test_loader_is_idempotent_for_the_same_hash() -> None:
    store = InMemoryLegalStore()
    document = _gdpr_document()
    first = load_parsed_documents(store, [document])
    second = load_parsed_documents(store, [document])
    assert first.versions_written == 1
    assert second.versions_unchanged == 1
    assert second.versions_written == 0
    key = ("eu-reg-gdpr", "32016R0679", "bg")
    assert len(store.provisions[key]) == len(document.provisions)


def test_loader_writes_a_new_version_when_the_hash_changes() -> None:
    store = InMemoryLegalStore()
    original = _gdpr_document()
    load_parsed_documents(store, [original])
    updated_xml = (
        (FIXTURES / "eu" / "gdpr_excerpt_bg.formex.xml")
        .read_text(encoding="utf-8")
        .replace("Предмет и цели", "Предмет и цели (поправка)")
        .encode("utf-8")
    )
    updated = _gdpr_document(updated_xml)
    stats = load_parsed_documents(store, [updated])
    assert stats.versions_written == 1
    key = ("eu-reg-gdpr", "32016R0679", "bg")
    article = next(item for item in store.provisions[key] if item.key == "art.1")
    assert article.heading == "Предмет и цели (поправка)"


def test_new_in_force_version_retires_the_previous_one() -> None:
    store = InMemoryLegalStore()
    first = _gdpr_document()
    load_parsed_documents(store, [first])
    second = first.model_copy(
        update={
            "version_label": "02016R0679-20160504",
            "sha256": "abc123",
            "is_in_force": True,
        }
    )
    load_parsed_documents(store, [second])
    old = store.versions[("eu-reg-gdpr", "32016R0679", "bg")]
    new = store.versions[("eu-reg-gdpr", "02016R0679-20160504", "bg")]
    assert old["is_in_force"] is False
    assert new["is_in_force"] is True


def test_dry_run_jsonl_export_for_local_bulgarian_file(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "labour.jsonl"
    result = ingest(
        scope="bg",
        dry_run=True,
        jsonl_path=jsonl_path,
        bg_files={"bg-labour-code": FIXTURES / "bg" / "labour_code_excerpt.txt"},
        raw_root=tmp_path / "raw",
    )
    assert result.documents
    labour = next(item for item in result.documents if item.document_slug == "bg-labour-code")
    assert labour.article_count() == 4
    assert jsonl_path.is_file()
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert any('"record_type": "provision"' in line for line in lines)
    # Other BG registry documents are absent locally and reported, not scraped.
    assert any("bg-zzp" in error for error in result.errors)


def test_bg_parser_document_round_trip_into_memory_store() -> None:
    parsed = parse_bg_text(
        (FIXTURES / "bg" / "labour_code_excerpt.txt").read_text(encoding="utf-8"),
        document_slug="bg-labour-code",
        document_type="code",
        title_bg="Кодекс на труда",
        title_en="Labour Code",
        domains=["labour"],
        version_label="excerpt",
        source_url="https://iisda.government.bg/regulatory/704",
        retrieved_at=datetime.now(UTC),
    )
    store = InMemoryLegalStore()
    stats = store.load_document(parsed)
    assert stats.provisions_written == len(parsed.provisions)
    assert stats.references_written >= 1
