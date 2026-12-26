"""Offline tests for the Bulgarian statutory parser."""

from datetime import UTC, datetime
from pathlib import Path

from rights_rag.ingestion.bg_parser import parse_bg_file, parse_bg_structure, parse_bg_text

FIXTURES = Path(__file__).parent / "fixtures" / "bg"


def test_text_parser_extracts_labour_code_structure() -> None:
    text = (FIXTURES / "labour_code_excerpt.txt").read_text(encoding="utf-8")
    provisions = parse_bg_structure(text)
    articles = [item for item in provisions if item.level == "article"]
    assert [item.number for item in articles] == ["1", "2", "2а", "155"]
    article_1 = next(item for item in articles if item.number == "1")
    assert article_1.heading == "Предмет и цел"
    assert article_1.amendment_notes is not None
    assert "Изм." in article_1.amendment_notes
    alineas = [item.number for item in provisions if item.parent_key == "art.155"]
    assert alineas == ["1", "2", "3", "4"]
    article_155 = next(item for item in articles if item.number == "155")
    assert article_155.heading == "Основен и удължен платен годишен отпуск"
    assert any(ref.to_label == "чл. 224, ал. 1" for ref in article_155.references)
    points = [item.number for item in provisions if item.level == "point"]
    assert points == ["1", "2"]
    assert all("Сиела" not in item.text for item in provisions)


def test_pdf_and_docx_parsers_extract_the_same_articles() -> None:
    kwargs = dict(
        document_slug="bg-labour-code",
        document_type="code",
        title_bg="Кодекс на труда",
        title_en="Labour Code",
        domains=["labour"],
        version_label="excerpt",
        source_url="https://iisda.government.bg/regulatory_file/704_4867",
        retrieved_at=datetime.now(UTC),
    )
    pdf = parse_bg_file(FIXTURES / "labour_code_excerpt.pdf", **kwargs)
    docx = parse_bg_file(FIXTURES / "labour_code_excerpt.docx", **kwargs)
    text = parse_bg_text(
        (FIXTURES / "labour_code_excerpt.txt").read_text(encoding="utf-8"),
        content_format="text",
        **kwargs,
    )
    assert pdf.article_count() == docx.article_count() == text.article_count() == 4
    assert pdf.content_format == "pdf"
    assert docx.content_format == "docx"
