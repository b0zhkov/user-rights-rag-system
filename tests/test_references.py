"""Cross-reference extraction for EU and Bulgarian legal text."""

from rights_rag.ingestion.references import extract_references


def test_bulgarian_statute_references() -> None:
    refs = extract_references(
        "обезщетение, изчислено по реда на чл. 224, ал. 1 и чл. 155, ал. 2.",
        language="bg",
        jurisdiction="BG",
    )
    labels = {item.to_label for item in refs}
    assert "чл. 224, ал. 1" in labels
    assert "чл. 155, ал. 2" in labels


def test_eu_bulgarian_paragraph_references() -> None:
    refs = extract_references(
        "съгласно член 6, параграф 1, буква а) или член 9, параграф 2",
        language="bg",
        jurisdiction="EU",
    )
    labels = {item.to_label for item in refs}
    assert "член 6, параграф 1, буква а)" in labels
    assert "член 9, параграф 2" in labels


def test_eu_english_article_references() -> None:
    refs = extract_references(
        "according to point (a) of Article 6(1) and Article 21(1)",
        language="en",
        jurisdiction="EU",
    )
    labels = {item.to_label for item in refs}
    assert "Article 6(1)(a)" in labels
    assert "Article 21(1)" in labels
