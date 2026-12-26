"""Golden dataset integrity and retrieval metric tests."""

import json
from pathlib import Path

from eval.retrieval import (
    ExpectedProvision,
    format_markdown_table,
    load_golden,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    run_evaluation,
)

from rights_rag.retrieval.models import RetrievalChunk, SearchHit

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden_retrieval.jsonl"


def _hit(article: str, rank: int, slug: str = "eu-reg-gdpr") -> SearchHit:
    chunk = RetrievalChunk(
        chunk_id=f"{slug}|{article}|{rank}",
        provision_key=f"art.{article}",
        parent_article_key=f"art.{article}",
        parent_article_text="text",
        document_slug=slug,
        act_title="GDPR",
        act_title_bg="GDPR",
        jurisdiction="EU",
        document_type="regulation",
        language="en",
        version_label="v",
        article=article,
        breadcrumb=f"Article {article}",
        text="text",
        text_for_embedding="text",
        text_for_lexical="text",
    )
    return SearchHit(chunk=chunk, score=1.0, rank=rank, matched_text="text")


def test_golden_dataset_has_fifty_bilingual_questions() -> None:
    questions = load_golden(GOLDEN)
    assert len(questions) == 50
    languages = {question.language for question in questions}
    domains = {question.domain for question in questions}
    assert languages == {"bg", "en"}
    assert domains == {"consumer", "air_passenger", "personal_data", "labour"}
    raw = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]
    assert all(item["expected"] for item in raw)


def test_metric_helpers_reward_early_relevant_hits() -> None:
    expected = (ExpectedProvision(document_slug="eu-reg-gdpr", article="17"),)
    hits = [_hit("15", 1), _hit("17", 2), _hit("16", 3)]
    assert recall_at_k(hits, expected, 1) == 0.0
    assert recall_at_k(hits, expected, 2) == 1.0
    assert reciprocal_rank(hits, expected) == 0.5
    assert ndcg_at_k(hits, expected, 5) > 0.0
    missed = [_hit("15", 1), _hit("16", 2)]
    assert reciprocal_rank(missed, expected) == 0.0
    assert ndcg_at_k(missed, expected, 5) == 0.0


def test_eval_harness_reports_all_retrieval_modes() -> None:
    rows = run_evaluation()
    assert [row.mode for row in rows] == [
        "bm25_only",
        "dense_only",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
    ]
    table = format_markdown_table(rows)
    assert "Recall@1" in table
    assert "nDCG@5" in table
    hybrid = next(row for row in rows if row.mode == "hybrid_rrf")
    rerank = next(row for row in rows if row.mode == "hybrid_rrf_rerank")
    assert hybrid.questions == 50
    assert hybrid.recall_at_10 >= 0.8
    assert rerank.mrr >= hybrid.mrr - 0.05
    assert rerank.recall_at_1 >= 0.3
