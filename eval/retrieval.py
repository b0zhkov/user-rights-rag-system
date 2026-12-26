"""Offline retrieval evaluation over the Phase 5 golden question set."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rights_rag.retrieval.index import build_retriever, load_parsed_jsonl  # noqa: E402
from rights_rag.retrieval.models import RetrievalMode, SearchHit, SearchQuery  # noqa: E402

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_retrieval.jsonl"
CORPUS_PATH = Path(__file__).resolve().parent / "corpus" / "mvp_retrieval_corpus.jsonl"
MODES: tuple[RetrievalMode, ...] = (
    "bm25_only",
    "dense_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
)
DEFAULT_MODE: RetrievalMode = "hybrid_rrf_rerank"


@dataclass(frozen=True)
class ExpectedProvision:
    document_slug: str
    article: str
    paragraph: str | None = None


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    question: str
    language: str
    domain: str
    expected: tuple[ExpectedProvision, ...]


@dataclass
class ModeMetrics:
    mode: str
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_5: float
    questions: int
    language: str | None = None


@dataclass
class EvaluationReport:
    questions: int
    modes: list[ModeMetrics]
    language_breakdown: list[ModeMetrics]


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenQuestion]:
    questions: list[GoldenQuestion] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            expected = tuple(
                ExpectedProvision(
                    document_slug=item["document_slug"],
                    article=str(item["article"]),
                    paragraph=str(item["paragraph"]) if item.get("paragraph") else None,
                )
                for item in record["expected"]
            )
            questions.append(
                GoldenQuestion(
                    id=record["id"],
                    question=record["question"],
                    language=record["language"],
                    domain=record["domain"],
                    expected=expected,
                )
            )
    return questions


def hit_is_relevant(hit: SearchHit, expected: Sequence[ExpectedProvision]) -> bool:
    for item in expected:
        if hit.chunk.document_slug != item.document_slug:
            continue
        if hit.chunk.article != item.article:
            continue
        if item.paragraph and hit.chunk.paragraph != item.paragraph:
            continue
        return True
    return False


def recall_at_k(hits: Sequence[SearchHit], expected: Sequence[ExpectedProvision], k: int) -> float:
    if not expected:
        return 0.0
    found = 0
    top = hits[:k]
    for item in expected:
        if any(
            hit.chunk.document_slug == item.document_slug
            and hit.chunk.article == item.article
            and (item.paragraph is None or hit.chunk.paragraph == item.paragraph)
            for hit in top
        ):
            found += 1
    return found / len(expected)


def reciprocal_rank(hits: Sequence[SearchHit], expected: Sequence[ExpectedProvision]) -> float:
    for hit in hits:
        if hit_is_relevant(hit, expected):
            return 1.0 / hit.rank
    return 0.0


def ndcg_at_k(hits: Sequence[SearchHit], expected: Sequence[ExpectedProvision], k: int) -> float:
    gains = [1.0 if hit_is_relevant(hit, expected) else 0.0 for hit in hits[:k]]
    dcg = sum(gain / math.log2(index + 1) for index, gain in enumerate(gains, start=1))
    ideal_hits = min(k, max(1, len({(item.document_slug, item.article) for item in expected})))
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def evaluate_mode(
    retriever,
    questions: Sequence[GoldenQuestion],
    mode: RetrievalMode,
    *,
    language: str | None = None,
) -> ModeMetrics:
    totals = {
        "recall_at_1": 0.0,
        "recall_at_3": 0.0,
        "recall_at_5": 0.0,
        "recall_at_10": 0.0,
        "mrr": 0.0,
        "ndcg_at_5": 0.0,
    }
    for question in questions:
        hits = retriever.search(
            SearchQuery(
                text=question.question,
                language=question.language,  # type: ignore[arg-type]
                domain=question.domain,  # type: ignore[arg-type]
                top_k=10,
                mode=mode,
                expand_parent=True,
            )
        )
        totals["recall_at_1"] += recall_at_k(hits, question.expected, 1)
        totals["recall_at_3"] += recall_at_k(hits, question.expected, 3)
        totals["recall_at_5"] += recall_at_k(hits, question.expected, 5)
        totals["recall_at_10"] += recall_at_k(hits, question.expected, 10)
        totals["mrr"] += reciprocal_rank(hits, question.expected)
        totals["ndcg_at_5"] += ndcg_at_k(hits, question.expected, 5)
    n = len(questions) or 1
    label = mode if language is None else f"{mode}:{language}"
    return ModeMetrics(
        mode=label,
        recall_at_1=totals["recall_at_1"] / n,
        recall_at_3=totals["recall_at_3"] / n,
        recall_at_5=totals["recall_at_5"] / n,
        recall_at_10=totals["recall_at_10"] / n,
        mrr=totals["mrr"] / n,
        ndcg_at_5=totals["ndcg_at_5"] / n,
        questions=len(questions),
        language=language,
    )


def format_markdown_table(rows: Iterable[ModeMetrics]) -> str:
    header = (
        "| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@5 |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header]
    for row in rows:
        lines.append(
            f"| {row.mode} | {row.recall_at_1:.3f} | {row.recall_at_3:.3f} | "
            f"{row.recall_at_5:.3f} | {row.recall_at_10:.3f} | {row.mrr:.3f} | "
            f"{row.ndcg_at_5:.3f} |"
        )
    return "\n".join(lines)


def run_evaluation(
    *,
    golden_path: Path = GOLDEN_PATH,
    corpus_path: Path = CORPUS_PATH,
    modes: Sequence[RetrievalMode] = MODES,
) -> list[ModeMetrics]:
    return run_evaluation_report(
        golden_path=golden_path,
        corpus_path=corpus_path,
        modes=modes,
    ).modes


def run_evaluation_report(
    *,
    golden_path: Path = GOLDEN_PATH,
    corpus_path: Path = CORPUS_PATH,
    modes: Sequence[RetrievalMode] = MODES,
) -> EvaluationReport:
    if not corpus_path.is_file():
        raise FileNotFoundError(f"retrieval corpus not found: {corpus_path}")
    questions = load_golden(golden_path)
    documents = load_parsed_jsonl(corpus_path)
    retriever = build_retriever(documents, embedding_provider="hash", reranker_provider="lexical")
    mode_rows = [evaluate_mode(retriever, questions, mode) for mode in modes]
    language_rows = [
        evaluate_mode(
            retriever,
            [question for question in questions if question.language == language],
            DEFAULT_MODE,
            language=language,
        )
        for language in ("bg", "en")
    ]
    return EvaluationReport(
        questions=len(questions),
        modes=mode_rows,
        language_breakdown=language_rows,
    )


def default_mode_metrics(report: EvaluationReport) -> ModeMetrics:
    for row in report.modes:
        if row.mode == DEFAULT_MODE:
            return row
    if not report.modes:
        raise ValueError("evaluation produced no mode metrics")
    return report.modes[-1]


def gate_failures(
    metrics: ModeMetrics,
    *,
    min_recall_at_10: float | None = None,
    min_mrr: float | None = None,
    min_ndcg_at_5: float | None = None,
) -> list[str]:
    failures: list[str] = []
    if min_recall_at_10 is not None and metrics.recall_at_10 < min_recall_at_10:
        failures.append(
            "Recall@10 "
            f"{metrics.recall_at_10:.3f} is below --min-recall-at-10 {min_recall_at_10:.3f}"
        )
    if min_mrr is not None and metrics.mrr < min_mrr:
        failures.append(f"MRR {metrics.mrr:.3f} is below --min-mrr {min_mrr:.3f}")
    if min_ndcg_at_5 is not None and metrics.ndcg_at_5 < min_ndcg_at_5:
        failures.append(
            f"nDCG@5 {metrics.ndcg_at_5:.3f} is below --min-ndcg-at-5 {min_ndcg_at_5:.3f}"
        )
    return failures


def report_payload(report: EvaluationReport) -> dict[str, object]:
    return {
        "questions": report.questions,
        "modes": [asdict(row) for row in report.modes],
        "language_breakdown": [asdict(row) for row in report.language_breakdown],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 5 retrieval modes")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print metrics as JSON instead of Markdown",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Write the evaluation artifact to this path",
    )
    parser.add_argument("--min-recall-at-10", type=float)
    parser.add_argument("--min-mrr", type=float)
    parser.add_argument("--min-ndcg-at-5", type=float)
    args = parser.parse_args(argv)
    report = run_evaluation_report(golden_path=args.golden, corpus_path=args.corpus)
    payload = report_payload(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Golden questions: {report.questions}")
        print()
        print(format_markdown_table(report.modes))
        print()
        print(f"Language breakdown for {DEFAULT_MODE}:")
        print()
        print(format_markdown_table(report.language_breakdown))
    failures = gate_failures(
        default_mode_metrics(report),
        min_recall_at_10=args.min_recall_at_10,
        min_mrr=args.min_mrr,
        min_ndcg_at_5=args.min_ndcg_at_5,
    )
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
