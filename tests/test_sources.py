"""Unit tests for the YAML source registry loader."""

from pathlib import Path

import pytest
import yaml

from rights_rag.constants import MVP_DOMAIN_IDS, REQUIRED_EU_CELEX
from rights_rag.sources.loader import SourceRegistryError, load_source_registry
from tests.conftest import SOURCES_PATH


def test_registry_loads_four_mvp_domains() -> None:
    registry = load_source_registry(SOURCES_PATH)
    assert {domain.id for domain in registry.domains} == set(MVP_DOMAIN_IDS)
    assert len(registry.domains) == 4


def test_registry_includes_required_eu_celex_in_bg_and_en() -> None:
    registry = load_source_registry(SOURCES_PATH)
    documents = {document.celex: document for document in registry.documents if document.celex}
    for celex in REQUIRED_EU_CELEX:
        document = documents[celex]
        assert set(document.languages) == {"bg", "en"}
        assert "cellar-rest" in document.source_ids


def test_regulation_261_notes_amending_regulation_2026_2202() -> None:
    registry = load_source_registry(SOURCES_PATH)
    passenger = next(document for document in registry.documents if document.celex == "32004R0261")
    blob = " ".join(
        [passenger.notes or "", *[version.notes or "" for version in passenger.versions]]
    )
    assert "2026/2202" in blob
    future = next(
        version for version in passenger.versions if version.version_label == "02004R0261-20271023"
    )
    assert future.in_force is False
    current = next(
        version for version in passenger.versions if version.version_label == "02004R0261-20050217"
    )
    assert current.in_force is True


def test_bulgarian_sources_have_compliance_notes() -> None:
    registry = load_source_registry(SOURCES_PATH)
    bg_sources = [source for source in registry.sources if source.jurisdiction == "BG"]
    assert bg_sources
    for source in bg_sources:
        assert source.compliance.robots_txt.strip()
        assert source.compliance.licensing.strip()
        assert source.compliance.notes.strip()


def test_lex_bg_is_not_configured_for_automated_scraping() -> None:
    registry = load_source_registry(SOURCES_PATH)
    lex = next(source for source in registry.sources if source.id == "lex-bg-manual")
    assert lex.fetch_method == "manual_verification_only"
    assert lex.compliance.automated_fetch_allowed is False
    automated = [
        source
        for source in registry.sources
        if source.compliance.automated_fetch_allowed
        and ("lex.bg" in source.homepage or any("lex.bg" in url for url in source.urls.values()))
    ]
    assert automated == []


def test_cellar_is_the_automated_eu_text_source() -> None:
    registry = load_source_registry(SOURCES_PATH)
    cellar = next(source for source in registry.sources if source.id == "cellar-rest")
    assert cellar.fetch_method == "cellar_rest"
    assert cellar.compliance.automated_fetch_allowed is True
    assert registry.cellar.language_headers == {"bg": "bul", "en": "eng"}


def test_loader_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SourceRegistryError, match="not found"):
        load_source_registry(tmp_path / "missing.yml")


def test_loader_rejects_automated_lex_bg(tmp_path: Path) -> None:
    raw = yaml.safe_load(SOURCES_PATH.read_text(encoding="utf-8"))
    for source in raw["sources"]:
        if source["id"] == "lex-bg-manual":
            source["fetch_method"] = "manual_download"
            source["compliance"]["automated_fetch_allowed"] = True
    broken = tmp_path / "broken.yml"
    broken.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(SourceRegistryError):
        load_source_registry(broken)


def test_loader_rejects_missing_mvp_domain(tmp_path: Path) -> None:
    raw = yaml.safe_load(SOURCES_PATH.read_text(encoding="utf-8"))
    raw["domains"] = [domain for domain in raw["domains"] if domain["id"] != "labour"]
    broken = tmp_path / "broken.yml"
    broken.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(SourceRegistryError):
        load_source_registry(broken)
