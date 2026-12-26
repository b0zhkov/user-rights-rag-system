"""Bulgarian stemming, BM25, and FTS helper tests."""

from rights_rag.retrieval.lexical import (
    BM25Index,
    detect_language,
    lexical_tokens,
    postgres_fts_query,
    stem_bulgarian,
    stem_english,
)


def test_detect_language_from_script() -> None:
    assert detect_language("Колко дни отпуск имам?") == "bg"
    assert detect_language("How many days of leave do I have?") == "en"


def test_bulgarian_stemmer_collapses_common_inflections() -> None:
    assert stem_bulgarian("отпуските") == stem_bulgarian("отпуск")
    assert stem_bulgarian("отпуската") == stem_bulgarian("отпуск")
    assert stem_bulgarian("платения") == stem_bulgarian("платен")
    assert stem_bulgarian("данните") == stem_bulgarian("данни")
    assert stem_bulgarian("личните") == stem_bulgarian("лични")
    assert stem_bulgarian("полета") == stem_bulgarian("полет")
    assert stem_bulgarian("полетът") == stem_bulgarian("полет")
    assert stem_bulgarian("шефът") == "работодател"


def test_colloquial_leave_query_shares_stems_with_statute() -> None:
    query = set(lexical_tokens("Шефът не ми пуска отпуска.", "bg"))
    statute = set(
        lexical_tokens("Всеки работник или служител има право на платен годишен отпуск.", "bg")
    )
    assert "отпуск" in query
    assert "отпуск" in statute
    assert "работодател" in query


def test_english_stemmer_and_fts_query() -> None:
    assert stem_english("cancelled") == "cancel"
    tokens = lexical_tokens("My flight was cancelled.", "en")
    assert "flight" in tokens
    assert "cancel" in tokens
    query = postgres_fts_query("платен годишен отпуск", "bg")
    assert "отпуск" in query
    assert "|" in query


def test_bm25_ranks_matching_leave_chunk_first() -> None:
    index = BM25Index()
    index.add("leave", lexical_tokens("платен годишен отпуск 20 работни дни", "bg"))
    index.add("erasure", lexical_tokens("право на изтриване на лични данни", "bg"))
    hits = index.search(lexical_tokens("колко дни отпуск", "bg"), top_k=2)
    assert hits
    assert hits[0][0] == "leave"
    assert hits[0][1] > 0
