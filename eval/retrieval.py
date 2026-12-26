"""Offline retrieval evaluation over the Phase 2 golden question set."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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
    retriever, questions: Sequence[GoldenQuestion], mode: RetrievalMode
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
    return ModeMetrics(
        mode=mode,
        recall_at_1=totals["recall_at_1"] / n,
        recall_at_3=totals["recall_at_3"] / n,
        recall_at_5=totals["recall_at_5"] / n,
        recall_at_10=totals["recall_at_10"] / n,
        mrr=totals["mrr"] / n,
        ndcg_at_5=totals["ndcg_at_5"] / n,
        questions=len(questions),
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
    if not corpus_path.is_file():
        raise FileNotFoundError(f"retrieval corpus not found: {corpus_path}")
    questions = load_golden(golden_path)
    documents = load_parsed_jsonl(corpus_path)
    retriever = build_retriever(documents, embedding_provider="hash", reranker_provider="lexical")
    return [evaluate_mode(retriever, questions, mode) for mode in modes]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 retrieval modes")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print metrics as JSON instead of Markdown",
    )
    args = parser.parse_args(argv)
    rows = run_evaluation(golden_path=args.golden, corpus_path=args.corpus)
    if args.json:
        print(json.dumps([row.__dict__ for row in rows], indent=2))
        return
    print(f"Golden questions: {rows[0].questions if rows else 0}")
    print()
    print(format_markdown_table(rows))


if __name__ == "__main__":
    main()
