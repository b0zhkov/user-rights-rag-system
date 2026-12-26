"""Offline tests for the structure-aware EU parser."""

from datetime import UTC, datetime
from pathlib import Path

from rights_rag.ingestion.eu_parser import parse_eu_payload, parse_formex, parse_markup

FIXTURES = Path(__file__).parent / "fixtures" / "eu"


def test_formex_extracts_gdpr_hierarchy_and_references() -> None:
    provisions = parse_formex((FIXTURES / "gdpr_excerpt_bg.formex.xml").read_bytes(), language="bg")
    articles = [item for item in provisions if item.level == "article"]
    assert [item.number for item in articles] == ["1", "17"]
    article_17 = next(item for item in provisions if item.key == "art.17")
    assert article_17.heading == "Право на изтриване (право да бъдеш забравен)"
    letters = [item for item in provisions if item.parent_key == "art.17/para.1"]
    assert [item.number for item in letters] == ["а", "б"]
    labels = {ref.to_label for ref in article_17.references}
    assert "член 6, параграф 1, буква а)" in labels
    chapters = [item.number for item in provisions if item.level == "chapter"]
    sections = [item.number for item in provisions if item.level == "section"]
    assert chapters == ["I", "III"]
    assert sections == ["3"]


def test_consolidated_xhtml_extracts_article_17_in_english() -> None:
    provisions = parse_markup(
        (FIXTURES / "gdpr_excerpt_en.xhtml").read_bytes(),
        language="en",
        content_format="xhtml",
    )
    article = next(item for item in provisions if item.key == "art.17")
    assert article.heading == "Right to erasure (‘right to be forgotten’)"
    assert "right to obtain from the controller the erasure" in article.text
    letters = [item.number for item in provisions if item.parent_key == "art.17/para.1"]
    assert letters == ["a", "b"]
    assert any(ref.to_label == "Article 6(1)(a)" for ref in article.references)


def test_original_oj_xhtml_and_html_fallback_extract_articles() -> None:
    oj = parse_markup(
        (FIXTURES / "reg261_excerpt_bg_oj.xhtml").read_bytes(),
        language="bg",
        content_format="xhtml",
    )
    html = parse_markup(
        (FIXTURES / "reg261_excerpt_en.html").read_bytes(),
        language="en",
        content_format="html",
    )
    assert [item.number for item in oj if item.level == "article"] == ["1", "5"]
    assert [item.number for item in html if item.level == "article"] == ["1", "7"]
    article_7 = next(item for item in html if item.key == "art.7")
    assert "EUR 250" in article_7.text


def test_amending_regulation_does_not_promote_quoted_articles() -> None:
    provisions = parse_markup(
        (FIXTURES / "reg2026_2202_excerpt_bg.xhtml").read_bytes(),
        language="bg",
        content_format="xhtml",
    )
    articles = [item for item in provisions if item.level == "article"]
    assert [item.number for item in articles] == ["1", "3"]
    assert "се изменя, както следва" in articles[0].text
    assert "23 октомври 2027" in articles[1].text


def test_parse_eu_payload_from_formex_zip() -> None:
    parsed = parse_eu_payload(
        (FIXTURES / "gdpr_excerpt_bg.formex.zip").read_bytes(),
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
    assert parsed.content_format == "formex"
    assert parsed.article_count() == 2
    assert parsed.sha256
