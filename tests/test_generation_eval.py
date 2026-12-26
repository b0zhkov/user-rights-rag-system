"""Generation evaluation harness gates for citation precision and abstention."""

from eval.generation import format_report, load_cases, run_evaluation


def test_generation_golden_set_covers_answers_and_abstentions() -> None:
    cases = load_cases()
    assert len(cases) >= 16
    assert any(case.expect_abstain for case in cases)
    assert any(case.expect_obligations for case in cases)
    assert any(case.expect_clarification for case in cases)
    assert any(case.forbid_articles for case in cases)
    languages = {case.language for case in cases}
    assert languages == {"bg", "en"}


def test_offline_generation_eval_has_perfect_citation_precision() -> None:
    metrics = run_evaluation()
    report = format_report(metrics)
    assert "Citation precision" in report
    assert metrics.citation_precision == 1.0
    assert metrics.fabricated_citations == 0
    assert metrics.abstention_accuracy == 1.0
    assert metrics.obligations_presence == 1.0
    assert metrics.forbidden_article_violations == 0
    assert metrics.clarification_accuracy >= 0.9
