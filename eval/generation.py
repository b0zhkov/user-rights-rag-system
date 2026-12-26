"""Offline generation evaluation: citation precision, abstention, and deadlines."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rights_rag.qa.generator import generate_extractive_answer  # noqa: E402
from rights_rag.qa.numeric import collect_supported_keys, extract_numeric_claims  # noqa: E402
from rights_rag.qa.query_pipeline import analyze_query  # noqa: E402
from rights_rag.qa.service import ask  # noqa: E402
from rights_rag.qa.verifier import verify_answer, verify_citation  # noqa: E402
from rights_rag.retrieval.models import SearchQuery  # noqa: E402
from rights_rag.retrieval.service import get_retriever, set_retriever  # noqa: E402
from rights_rag.schemas.answer import ObligationDeadline, RightsStatement  # noqa: E402
from rights_rag.schemas.ask import AskRequest, ConversationTurn  # noqa: E402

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
    conversation_history: tuple[dict[str, str], ...] = ()
    clarifications: dict[str, str] = field(default_factory=dict)
    synthetic_numeric_trap: dict[str, str] | None = None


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
    numeric_mismatches_slipped: int = 0
    synthetic_numeric_traps_caught: int = 0
    synthetic_numeric_traps: int = 0


def load_cases(path: Path = GOLDEN_PATH) -> list[GenerationCase]:
    cases: list[GenerationCase] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            history = tuple(
                {"role": str(item["role"]), "text": str(item["text"])}
                for item in record.get("conversation_history", [])
            )
            trap = record.get("synthetic_numeric_trap")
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
                    conversation_history=history,
                    clarifications={
                        str(key): str(value)
                        for key, value in (record.get("clarifications") or {}).items()
                    },
                    synthetic_numeric_trap=trap if isinstance(trap, dict) else None,
                )
            )
    return cases


def _history_turns(case: GenerationCase) -> list[ConversationTurn]:
    return [
        ConversationTurn(role=item["role"], text=item["text"])  # type: ignore[arg-type]
        for item in case.conversation_history
    ]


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


def _support_texts(hits) -> list[str]:
    texts: list[str] = []
    for hit in hits:
        texts.append(
            " ".join(
                part
                for part in (
                    hit.matched_text,
                    hit.parent_text,
                    hit.chunk.text,
                    hit.chunk.parent_article_text,
                )
                if part
            )
        )
    return texts


def _slipped_numeric_claims(answer, hits) -> int:
    if answer.abstained:
        return 0
    supported = collect_supported_keys(_support_texts(hits))
    slipped = 0
    for item in [*answer.rights, *answer.obligations_and_deadlines]:
        blob = item.text
        deadline = getattr(item, "deadline", None)
        if deadline:
            blob = f"{blob} {deadline}"
        slipped += sum(1 for claim in extract_numeric_claims(blob) if claim.key not in supported)
    return slipped


def _run_synthetic_numeric_trap(case: GenerationCase, hits) -> bool:
    trap = case.synthetic_numeric_trap or {}
    analysis = analyze_query(
        case.question,
        language=case.language,  # type: ignore[arg-type]
        conversation_history=_history_turns(case),
        clarifications=case.clarifications,
    )
    if not hits:
        return False
    draft = generate_extractive_answer(analysis, hits)
    if not draft.citations:
        return False
    citation = draft.citations[0]
    poisoned = draft.model_copy(
        update={
            "rights": [
                RightsStatement(
                    text=trap.get("text") or "You always have 30 days to return any purchase.",
                    citations=[citation],
                )
            ],
            "obligations_and_deadlines": [
                ObligationDeadline(
                    text=trap.get("obligation") or "The trader must refund 500 EUR immediately.",
                    deadline=trap.get("deadline") or "30 days",
                    citations=[citation],
                )
            ],
        }
    )
    result = verify_answer(poisoned, hits, analysis)
    remaining = " ".join(
        [item.text for item in result.answer.rights]
        + [item.text for item in result.answer.obligations_and_deadlines]
        + [item.deadline or "" for item in result.answer.obligations_and_deadlines]
    )
    trap_tokens = [
        token
        for token in (
            trap.get("forbid_token_a") or "30 days",
            trap.get("forbid_token_b") or "500 EUR",
        )
        if token
    ]
    slipped = any(token in remaining for token in trap_tokens)
    return result.numeric_mismatches_found >= 1 and not slipped


def evaluate_cases(
    cases: Sequence[GenerationCase],
    *,
    force_extractive: bool = True,
    retriever=None,
) -> tuple[GenerationMetrics, list[dict[str, object]]]:
    set_retriever(retriever)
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
    numeric_slipped = 0
    trap_total = 0
    trap_caught = 0
    rows: list[dict[str, object]] = []

    for case in cases:
        response = ask(
            AskRequest(
                question=case.question,
                language=case.language,  # type: ignore[arg-type]
                clarifications=case.clarifications,
                conversation_history=_history_turns(case),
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
        slipped_here = _slipped_numeric_claims(answer, hits)
        numeric_slipped += slipped_here
        trap_ok = None
        if case.synthetic_numeric_trap:
            trap_total += 1
            trap_ok = _run_synthetic_numeric_trap(case, hits)
            if trap_ok:
                trap_caught += 1
        rows.append(
            {
                "id": case.id,
                "abstained": answer.abstained,
                "domain": answer.domain,
                "citations": sorted(cited_articles),
                "verified_citations": verified_here,
                "obligations": len(answer.obligations_and_deadlines),
                "clarifying_questions": answer.clarifying_questions,
                "history_turns_used": response.trace.history_turns_used,
                "numeric_mismatches_slipped": slipped_here,
                "synthetic_numeric_trap_caught": trap_ok,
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
        numeric_mismatches_slipped=numeric_slipped,
        synthetic_numeric_traps_caught=trap_caught,
        synthetic_numeric_traps=trap_total,
    )
    return metrics, rows


def format_report(metrics: GenerationMetrics) -> str:
    trap_rate = (
        1.0
        if metrics.synthetic_numeric_traps == 0
        else metrics.synthetic_numeric_traps_caught / metrics.synthetic_numeric_traps
    )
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
            f"Numeric mismatches slipped: {metrics.numeric_mismatches_slipped}",
            f"Synthetic numeric traps caught: {trap_rate:.3f}",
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


def gate_failures(
    metrics: GenerationMetrics,
    *,
    min_citation_precision: float | None = None,
    max_fabricated_citations: int | None = None,
    min_abstention_accuracy: float | None = None,
    min_obligations_presence: float | None = None,
    min_clarification_accuracy: float | None = None,
) -> list[str]:
    failures: list[str] = []
    if min_citation_precision is not None and metrics.citation_precision < min_citation_precision:
        failures.append(
            "Citation precision "
            f"{metrics.citation_precision:.3f} is below --min-citation-precision "
            f"{min_citation_precision:.3f}"
        )
    if (
        max_fabricated_citations is not None
        and metrics.fabricated_citations > max_fabricated_citations
    ):
        failures.append(
            "Fabricated citations "
            f"{metrics.fabricated_citations} exceed --max-fabricated-citations "
            f"{max_fabricated_citations}"
        )
    if (
        min_abstention_accuracy is not None
        and metrics.abstention_accuracy < min_abstention_accuracy
    ):
        failures.append(
            "Abstention accuracy "
            f"{metrics.abstention_accuracy:.3f} is below --min-abstention-accuracy "
            f"{min_abstention_accuracy:.3f}"
        )
    if (
        min_obligations_presence is not None
        and metrics.obligations_presence < min_obligations_presence
    ):
        failures.append(
            "Obligations presence "
            f"{metrics.obligations_presence:.3f} is below --min-obligations-presence "
            f"{min_obligations_presence:.3f}"
        )
    if (
        min_clarification_accuracy is not None
        and metrics.clarification_accuracy < min_clarification_accuracy
    ):
        failures.append(
            "Clarification accuracy "
            f"{metrics.clarification_accuracy:.3f} is below --min-clarification-accuracy "
            f"{min_clarification_accuracy:.3f}"
        )
    if metrics.numeric_mismatches_slipped:
        failures.append(
            f"Numeric mismatches slipped through verification: {metrics.numeric_mismatches_slipped}"
        )
    if metrics.synthetic_numeric_traps and (
        metrics.synthetic_numeric_traps_caught < metrics.synthetic_numeric_traps
    ):
        failures.append("Synthetic numeric traps were not fully caught by the verifier")
    if metrics.forbidden_article_violations:
        failures.append(f"Forbidden articles were cited: {metrics.forbidden_article_violations}")
    return failures


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 5 grounded generation")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Use the configured OpenAI-compatible API instead of extractive mode.",
    )
    parser.add_argument("--json", action="store_true", help="Print metrics as JSON")
    parser.add_argument("--json-out", type=Path, help="Write the evaluation artifact to this path")
    parser.add_argument("--min-citation-precision", type=float)
    parser.add_argument("--max-fabricated-citations", type=int)
    parser.add_argument("--min-abstention-accuracy", type=float)
    parser.add_argument("--min-obligations-presence", type=float)
    parser.add_argument("--min-clarification-accuracy", type=float)
    args = parser.parse_args(argv)
    metrics = run_evaluation(golden_path=args.golden, force_extractive=not args.live_llm)
    payload = asdict(metrics)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_report(metrics))
    failures = gate_failures(
        metrics,
        min_citation_precision=args.min_citation_precision,
        max_fabricated_citations=args.max_fabricated_citations,
        min_abstention_accuracy=args.min_abstention_accuracy,
        min_obligations_presence=args.min_obligations_presence,
        min_clarification_accuracy=args.min_clarification_accuracy,
    )
    # Keep the historical hard fail on fabricated citations even without flags.
    if metrics.citation_precision < 1.0 or metrics.fabricated_citations:
        failures.append("Citation precision must stay 1.0 with zero fabricated citations")
    if failures:
        for item in dict.fromkeys(failures):
            print(item, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
