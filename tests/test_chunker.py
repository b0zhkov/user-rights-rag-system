"""Structure-aware chunking tests."""

from datetime import UTC, datetime
from pathlib import Path

from rights_rag.ingestion.bg_parser import parse_bg_text
from rights_rag.ingestion.eu_parser import parse_eu_payload
from rights_rag.retrieval.chunker import chunk_document, expand_to_parent_article

FIXTURES = Path(__file__).parent / "fixtures"


def _gdpr_bg():
    return parse_eu_payload(
        (FIXTURES / "eu" / "gdpr_excerpt_bg.formex.xml").read_bytes(),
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
    )


def _labour():
    return parse_bg_text(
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


def test_eu_chunks_follow_paragraphs_and_keep_breadcrumbs() -> None:
    chunks = chunk_document(_gdpr_bg())
    assert [chunk.provision_key for chunk in chunks] == [
        "art.1/para.1",
        "art.1/para.2",
        "art.17/para.1",
        "art.17/para.2",
    ]
    article_17 = next(chunk for chunk in chunks if chunk.provision_key == "art.17/para.1")
    assert article_17.breadcrumb == "GDPR › Глава III › Раздел 3 › Член 17 › параграф 1"
    assert article_17.parent_article_key == "art.17"
    assert article_17.celex == "32016R0679"
    assert article_17.language == "bg"
    assert article_17.chapter == "III"
    assert article_17.section == "3"
    assert "GDPR" in article_17.text_for_embedding
    assert "изтриване" in article_17.text


def test_bulgarian_chunks_use_alineya_and_parent_article() -> None:
    chunks = chunk_document(_labour())
    leave = [chunk for chunk in chunks if chunk.article == "155"]
    assert [chunk.paragraph for chunk in leave] == ["1", "2", "3", "4"]
    assert all(chunk.subdivision_kind == "alineya" for chunk in leave)
    assert leave[0].breadcrumb == "КТ › Глава осма › Раздел I › Чл. 155 › ал. 1"
    parent = expand_to_parent_article(leave[3])
    assert "20 работни дни" in parent
    assert "платен годишен отпуск" in parent
    article_without_alineas = next(chunk for chunk in chunks if chunk.article == "2")
    assert article_without_alineas.level == "article"
    assert article_without_alineas.parent_article_key == "art.2"
