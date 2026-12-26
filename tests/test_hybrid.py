"""Hybrid retrieval, RRF, filters, and parent-child expansion tests."""

from datetime import UTC, date, datetime
from pathlib import Path

from rights_rag.ingestion.bg_parser import parse_bg_text
from rights_rag.ingestion.eu_parser import parse_eu_payload
from rights_rag.retrieval.embeddings import HashEmbeddingProvider, cosine_similarity
from rights_rag.retrieval.hybrid import reciprocal_rank_fusion
from rights_rag.retrieval.index import build_retriever
from rights_rag.retrieval.models import SearchQuery
from rights_rag.retrieval.reranker import LexicalOverlapReranker

FIXTURES = Path(__file__).parent / "fixtures"


def _retriever(*, include_future: bool = False):
    documents = [
        parse_eu_payload(
            (FIXTURES / "eu" / "gdpr_excerpt_bg.formex.xml").read_bytes(),
            language="bg",
            document_slug="eu-reg-gdpr",
            document_type="regulation",
            celex="32016R0679",
            version_label="02016R0679-20160504",
            title_bg="GDPR",
            title_en="GDPR",
            domains=["personal_data"],
            source_url="http://publications.europa.eu/resource/celex/32016R0679",
            retrieved_at=datetime.now(UTC),
            valid_from=date(2016, 5, 4),
            is_in_force=True,
        ),
        parse_bg_text(
            (FIXTURES / "bg" / "labour_code_excerpt.txt").read_text(encoding="utf-8"),
            document_slug="bg-labour-code",
            document_type="code",
            title_bg="Кодекс на труда",
            title_en="Labour Code",
            domains=["labour"],
            version_label="excerpt",
            source_url="https://iisda.government.bg/regulatory/704",
            retrieved_at=datetime.now(UTC),
            valid_from=date(2026, 11, 2),
        ),
    ]
    if include_future:
        documents.append(
            documents[0].model_copy(
                update={
                    "version_label": "future",
                    "is_in_force": False,
                    "valid_from": date(2027, 10, 23),
                    "sha256": "future",
                }
            )
        )
    return build_retriever(documents)


def test_rrf_prefers_items_ranked_high_in_both_lists() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]], k=60)
    assert fused[0][0] == "b"
    ids = [item[0] for item in fused]
    assert ids.index("a") < ids.index("c")
    assert ids.index("a") < ids.index("d")


def test_weighted_rrf_can_prefer_the_denser_ranking() -> None:
    fused = reciprocal_rank_fusion(
        [["lex-only", "shared"], ["dense-only", "shared"]],
        k=60,
        weights=(0.5, 1.5),
    )
    ids = [item[0] for item in fused]
    assert ids.index("dense-only") < ids.index("lex-only")


def test_hash_embeddings_are_deterministic_and_1024d() -> None:
    encoder = HashEmbeddingProvider()
    left = encoder.embed_query("платен годишен отпуск")
    right = encoder.embed_query("платен годишен отпуск")
    other = encoder.embed_query("изтриване на лични данни")
    assert left == right
    assert len(left) == 1024
    assert cosine_similarity(left, right) > cosine_similarity(left, other)


def test_hybrid_search_returns_erasure_article_and_parent_text() -> None:
    retriever = _retriever()
    hits = retriever.search(
        SearchQuery(text="Искам да ми изтрият личните данни", language="bg", top_k=3)
    )
    assert hits
    assert hits[0].chunk.article == "17"
    assert hits[0].parent_text is not None
    assert "изтриване" in hits[0].parent_text
    assert hits[0].chunk.parent_article_key == "art.17"


def test_domain_filter_and_in_force_filter() -> None:
    retriever = _retriever(include_future=True)
    labour_hits = retriever.search(
        SearchQuery(
            text="Колко дни платен годишен отпуск имам?",
            language="bg",
            domain="labour",
            top_k=5,
        )
    )
    assert labour_hits
    assert all(hit.chunk.document_slug == "bg-labour-code" for hit in labour_hits)
    assert labour_hits[0].chunk.article == "155"

    gdpr_hits = retriever.search(
        SearchQuery(
            text="изтриване на лични данни",
            language="bg",
            domain="personal_data",
            in_force_only=True,
            top_k=5,
        )
    )
    assert gdpr_hits
    assert all(hit.chunk.version_label != "future" for hit in gdpr_hits)
    assert all(hit.chunk.is_in_force for hit in gdpr_hits)


def test_as_of_excludes_future_effective_versions() -> None:
    retriever = _retriever(include_future=True)
    hits = retriever.search(
        SearchQuery(
            text="изтриване на лични данни",
            language="bg",
            as_of=date(2026, 12, 26),
            in_force_only=False,
            top_k=10,
        )
    )
    assert hits
    assert all(hit.chunk.version_label != "future" for hit in hits)


def test_offline_reranker_prefers_overlapping_passage() -> None:
    reranker = LexicalOverlapReranker()
    ranked = reranker.rerank(
        "paid annual leave",
        [
            "The data subject has the right to erasure of personal data.",
            "Every employee is entitled to paid annual leave.",
        ],
    )
    assert ranked[0][0] == 1


def test_offline_reranker_boosts_explicit_article_numbers() -> None:
    reranker = LexicalOverlapReranker()
    ranked = reranker.rerank(
        "What does Article 17 of the GDPR say?",
        [
            "Article 16 GDPR. The data subject has the right to rectification.",
            "Article 17 GDPR. The data subject has the right to erasure.",
        ],
    )
    assert ranked[0][0] == 1


def test_hybrid_rerank_keeps_parent_expansion_and_article_hits() -> None:
    retriever = _retriever()
    hits = retriever.search(
        SearchQuery(
            text="Искам да ми изтрият личните данни",
            language="bg",
            top_k=3,
            mode="hybrid_rrf_rerank",
        )
    )
    assert hits
    assert hits[0].chunk.article == "17"
    assert hits[0].rerank_score is not None
    assert hits[0].parent_text is not None
