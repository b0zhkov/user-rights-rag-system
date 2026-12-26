"""Offline generation evaluation: citation precision, abstention, and deadlines."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rights_rag.qa.service import ask  # noqa: E402
from rights_rag.qa.verifier import verify_citation  # noqa: E402
from rights_rag.retrieval.models import SearchQuery  # noqa: E402
from rights_rag.retrieval.service import get_retriever, set_retriever  # noqa: E402
from rights_rag.schemas.ask import AskRequest  # noqa: E402

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_generation.jsonl"


@dataclass(frozen=True)
class GenerationCase:
    id: str
    question: str
    language: str
    domain: str
    expect_abstain: bool
    expect_obligations: bool
    expect_clarification: bool
    expected_articles: tuple[str, ...]
    forbid_articles: tuple[str, ...] = ()


@dataclass
class GenerationMetrics:
    cases: int
    citation_precision: float
    fabricated_citations: int
    abstention_accuracy: float
    obligations_presence: float
    clarification_accuracy: float
    article_hit_rate: float
    forbidden_article_violations: int


def load_cases(path: Path = GOLDEN_PATH) -> list[GenerationCase]:
    cases: list[GenerationCase] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            cases.append(
                GenerationCase(
                    id=record["id"],
                    question=record["question"],
                    language=record["language"],
                    domain=record["domain"],
                    expect_abstain=bool(record["expect_abstain"]),
                    expect_obligations=bool(record["expect_obligations"]),
                    expect_clarification=bool(record["expect_clarification"]),
                    expected_articles=tuple(
                        str(item) for item in record.get("expected_articles", [])
                    ),
                    forbid_articles=tuple(str(item) for item in record.get("forbid_articles", [])),
                )
            )
    return cases


def _retrieved_hits(question: str, language: str, domain: str, rewritten: str):
    if domain == "out_of_scope":
        return []
    retriever = get_retriever()
    return retriever.search(
        SearchQuery(
            text=rewritten or question,
            language=language,  # type: ignore[arg-type]
            domain=domain,  # type: ignore[arg-type]
            top_k=8,
            mode="hybrid_rrf",
            expand_parent=True,
        )
    )


def evaluate_cases(
    cases: Sequence[GenerationCase],
    *,
    force_extractive: bool = True,
) -> tuple[GenerationMetrics, list[dict[str, object]]]:
    set_retriever(None)
    citation_total = 0
    citation_verified = 0
    fabricated = 0
    abstention_correct = 0
    obligation_cases = 0
    obligation_hits = 0
    clarification_correct = 0
    article_cases = 0
    article_hits = 0
    forbidden_violations = 0
    rows: list[dict[str, object]] = []

    for case in cases:
        response = ask(
            AskRequest(
                question=case.question,
                language=case.language,  # type: ignore[arg-type]
                force_extractive=force_extractive,
            )
        )
        answer = response.answer
        hits = _retrieved_hits(
            case.question,
            response.trace.language,
            response.trace.domain,
            response.trace.rewritten_query,
        )
        verified_here = 0
        for citation in answer.citations:
            citation_total += 1
            check = verify_citation(citation, hits)
            if check.verified:
                citation_verified += 1
                verified_here += 1
            else:
                fabricated += 1
        if answer.abstained == case.expect_abstain:
            abstention_correct += 1
        if case.expect_obligations:
            obligation_cases += 1
            if answer.obligations_and_deadlines:
                obligation_hits += 1
        if bool(answer.clarifying_questions) == case.expect_clarification:
            clarification_correct += 1
        cited_articles = {citation.article for citation in answer.citations}
        if case.expected_articles and not case.expect_abstain:
            article_cases += 1
            if cited_articles & set(case.expected_articles):
                article_hits += 1
        forbidden_violations += len(cited_articles & set(case.forbid_articles))
        rows.append(
            {
                "id": case.id,
                "abstained": answer.abstained,
                "domain": answer.domain,
                "citations": sorted(cited_articles),
                "verified_citations": verified_here,
                "obligations": len(answer.obligations_and_deadlines),
                "clarifying_questions": answer.clarifying_questions,
            }
        )

    n = len(cases) or 1
    precision = 1.0 if citation_total == 0 else citation_verified / citation_total
    metrics = GenerationMetrics(
        cases=len(cases),
        citation_precision=precision,
        fabricated_citations=fabricated,
        abstention_accuracy=abstention_correct / n,
        obligations_presence=(obligation_hits / obligation_cases) if obligation_cases else 1.0,
        clarification_accuracy=clarification_correct / n,
        article_hit_rate=(article_hits / article_cases) if article_cases else 1.0,
        forbidden_article_violations=forbidden_violations,
    )
    return metrics, rows


def format_report(metrics: GenerationMetrics) -> str:
    return "\n".join(
        [
            f"Cases: {metrics.cases}",
            f"Citation precision: {metrics.citation_precision:.3f}",
            f"Fabricated citations: {metrics.fabricated_citations}",
            f"Abstention accuracy: {metrics.abstention_accuracy:.3f}",
            f"Obligations/deadlines presence: {metrics.obligations_presence:.3f}",
            f"Clarification accuracy: {metrics.clarification_accuracy:.3f}",
            f"Expected-article hit rate: {metrics.article_hit_rate:.3f}",
            f"Forbidden-article violations: {metrics.forbidden_article_violations}",
        ]
    )


def run_evaluation(
    *,
    golden_path: Path = GOLDEN_PATH,
    force_extractive: bool = True,
) -> GenerationMetrics:
    cases = load_cases(golden_path)
    metrics, _rows = evaluate_cases(cases, force_extractive=force_extractive)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 grounded generation")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Use the configured OpenAI-compatible API instead of extractive mode.",
    )
    parser.add_argument("--json", action="store_true", help="Print metrics as JSON")
    args = parser.parse_args(argv)
    metrics = run_evaluation(golden_path=args.golden, force_extractive=not args.live_llm)
    if args.json:
        print(json.dumps(asdict(metrics), indent=2))
        return
    print(format_report(metrics))
    if metrics.citation_precision < 1.0 or metrics.fabricated_citations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
