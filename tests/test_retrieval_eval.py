"""Golden dataset integrity and retrieval metric tests."""

import json
from pathlib import Path

from eval.retrieval import (
    ExpectedProvision,
    default_mode_metrics,
    format_markdown_table,
    gate_failures,
    load_golden,
    main,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    run_evaluation,
    run_evaluation_report,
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


def test_golden_dataset_has_hundred_plus_balanced_bilingual_questions() -> None:
    questions = load_golden(GOLDEN)
    assert len(questions) >= 100
    languages = [question.language for question in questions]
    assert languages.count("bg") >= 50
    assert languages.count("en") >= 50
    assert abs(languages.count("bg") - languages.count("en")) <= 2
    domains = {question.domain for question in questions}
    assert domains == {"consumer", "air_passenger", "personal_data", "labour"}
    raw = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]
    assert all(item["expected"] for item in raw)
    blob = " ".join(item["question"] for item in raw).casefold()
    assert "чл. 17" in blob or "чл.17" in blob
    assert "article 7 of regulation 261/2004" in blob
    assert "2026/2202" in blob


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


def test_eval_harness_reports_all_retrieval_modes_and_languages() -> None:
    report = run_evaluation_report()
    rows = report.modes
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
    dense = next(row for row in rows if row.mode == "dense_only")
    bm25 = next(row for row in rows if row.mode == "bm25_only")
    assert hybrid.questions >= 100
    assert hybrid.recall_at_10 >= 0.8
    for metric in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr", "ndcg_at_5"):
        best_other = max(getattr(row, metric) for row in (bm25, dense, hybrid))
        assert getattr(rerank, metric) + 1e-12 >= best_other
    languages = {row.language for row in report.language_breakdown}
    assert languages == {"bg", "en"}
    assert all(row.questions >= 50 for row in report.language_breakdown)


def test_retrieval_cli_json_out_and_regression_gates(tmp_path: Path) -> None:
    artifact = tmp_path / "retrieval.json"
    main(
        [
            "--json-out",
            str(artifact),
            "--min-recall-at-10",
            "0.90",
            "--min-mrr",
            "0.60",
            "--min-ndcg-at-5",
            "0.70",
        ]
    )
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["questions"] >= 100
    assert payload["language_breakdown"]
    report = run_evaluation_report()
    metrics = default_mode_metrics(report)
    assert not gate_failures(metrics, min_recall_at_10=0.9, min_mrr=0.6, min_ndcg_at_5=0.7)
    try:
        main(["--min-recall-at-10", "1.1"])
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("expected retrieval gate failure to exit non-zero")


def test_legacy_run_evaluation_still_returns_mode_rows() -> None:
    rows = run_evaluation()
    assert len(rows) == 4
