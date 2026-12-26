"""Generation evaluation harness gates for citation precision and abstention."""

import json
from pathlib import Path

from eval.generation import format_report, gate_failures, load_cases, main, run_evaluation

from rights_rag.qa.query_pipeline import classify_domain
from rights_rag.qa.service import ask
from rights_rag.retrieval.service import set_retriever
from rights_rag.schemas.ask import AskRequest


def test_generation_golden_set_covers_answers_and_abstentions() -> None:
    cases = load_cases()
    assert len(cases) >= 40
    assert any(case.expect_abstain for case in cases)
    assert any(case.expect_obligations for case in cases)
    assert any(case.expect_clarification for case in cases)
    assert any(case.forbid_articles for case in cases)
    assert any(case.conversation_history for case in cases)
    assert any(case.synthetic_numeric_trap for case in cases)
    languages = {case.language for case in cases}
    assert languages == {"bg", "en"}
    domains = {case.domain for case in cases}
    assert {"consumer", "air_passenger", "personal_data", "labour", "out_of_scope"} <= domains
    blob = " ".join(case.question for case in cases).casefold()
    assert "article 999" in blob
    assert "article 400" in blob
    assert "traffic fine" in blob
    assert "divorce" in blob


def test_offline_generation_eval_has_perfect_citation_precision() -> None:
    metrics = run_evaluation()
    report = format_report(metrics)
    assert "Citation precision" in report
    assert metrics.cases >= 40
    assert metrics.citation_precision == 1.0
    assert metrics.fabricated_citations == 0
    assert metrics.abstention_accuracy == 1.0
    assert metrics.obligations_presence == 1.0
    assert metrics.forbidden_article_violations == 0
    assert metrics.clarification_accuracy == 1.0
    assert metrics.numeric_mismatches_slipped == 0
    assert metrics.synthetic_numeric_traps_caught == metrics.synthetic_numeric_traps
    assert not gate_failures(
        metrics,
        min_citation_precision=1.0,
        max_fabricated_citations=0,
        min_abstention_accuracy=1.0,
        min_obligations_presence=1.0,
        min_clarification_accuracy=1.0,
    )


def test_generation_cli_json_out_and_failing_gate(tmp_path: Path) -> None:
    artifact = tmp_path / "generation.json"
    main(
        [
            "--json-out",
            str(artifact),
            "--min-citation-precision",
            "1.0",
            "--max-fabricated-citations",
            "0",
            "--min-abstention-accuracy",
            "1.0",
            "--min-obligations-presence",
            "1.0",
            "--min-clarification-accuracy",
            "1.0",
        ]
    )
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["cases"] >= 40
    assert payload["numeric_mismatches_slipped"] == 0
    try:
        main(["--min-citation-precision", "1.1"])
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("expected generation gate failure to exit non-zero")


def test_fabricated_article_lookup_abstains() -> None:
    set_retriever(None)
    response = ask(
        AskRequest(
            question="What does Article 400 of Regulation 261/2004 say?",
            force_extractive=True,
        )
    )
    assert response.answer.abstained is True
    assert response.answer.citations == []
    assert all(citation.article != "400" for citation in response.answer.citations)


def test_traffic_and_divorce_questions_are_out_of_scope() -> None:
    assert classify_domain("How do I contest a traffic fine?")[0] == "out_of_scope"
    assert classify_domain("Как се подава молба за развод?")[0] == "out_of_scope"
