"""Live benchmark harness for retrieval, generation, latency, memory, and cost.

The default ``offline`` profile uses the deterministic hash embedder, lexical
reranker, and extractive generator so CI can run without GPU weights or API
keys. ``neural`` loads BAAI/bge-m3 and BAAI/bge-reranker-v2-m3. ``full`` adds
an OpenAI-compatible live LLM.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (str(ROOT), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)

from eval.generation import (  # noqa: E402
    GOLDEN_PATH as GENERATION_GOLDEN_PATH,
)
from eval.generation import (  # noqa: E402
    evaluate_cases,
    load_cases,
)
from eval.retrieval import CORPUS_PATH as FIXTURE_CORPUS_PATH  # noqa: E402
from eval.retrieval import (  # noqa: E402
    DEFAULT_MODE,
    evaluate_mode,
    load_golden,
)
from eval.retrieval import GOLDEN_PATH as RETRIEVAL_GOLDEN_PATH  # noqa: E402

from rights_rag.config import get_settings  # noqa: E402
from rights_rag.qa.generator import (  # noqa: E402
    SYSTEM_PROMPT,
    get_llm_provider,
    llm_configured,
)
from rights_rag.retrieval.embeddings import (  # noqa: E402
    BgeM3EmbeddingProvider,
    HashEmbeddingProvider,
)
from rights_rag.retrieval.index import (  # noqa: E402
    build_retriever,
    load_index,
    load_parsed_jsonl,
    retriever_from_chunks,
)
from rights_rag.retrieval.models import SearchQuery  # noqa: E402
from rights_rag.retrieval.reranker import (  # noqa: E402
    BgeRerankerV2M3,
    LexicalOverlapReranker,
)
from rights_rag.retrieval.service import set_retriever  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
PROFILES = ("offline", "neural", "full")
CORPUS_MODES = ("fixture", "processed")
NEURAL_INSTALL_HINT = (
    "Neural profile requires optional ML dependencies for BAAI/bge-m3 and "
    "BAAI/bge-reranker-v2-m3.\n"
    'Install them with: pip install -e ".[retrieval]"\n'
    "Then re-run: rights-rag benchmark --profile neural\n"
    "or: python eval/benchmark_live.py --profile neural"
)
FULL_KEY_HINT = (
    "Full profile requires an OpenAI-compatible API key.\n"
    "Set OPENAI_API_KEY or LLM_API_KEY (and LLM_API_BASE / LLM_MODEL for "
    "non-OpenAI endpoints), then re-run: rights-rag benchmark --profile full"
)


@dataclass
class LatencyStats:
    samples: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float


@dataclass
class TokenCostStats:
    input_tokens: int
    output_tokens: int
    input_price_per_1m: float
    output_price_per_1m: float
    estimated_usd_total: float
    estimated_usd_per_1000_queries: float
    queries: int


class TokenCountingProvider:
    """Wrap an LLM provider and estimate token usage from prompt and JSON output."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    def complete_json(self, *, system: str, user: str) -> dict[str, Any]:
        self.calls += 1
        self.input_tokens += estimate_tokens(system) + estimate_tokens(user)
        payload = self.inner.complete_json(system=system, user=user)
        self.output_tokens += estimate_tokens(json.dumps(payload, ensure_ascii=False))
        return payload


def estimate_tokens(text: str) -> int:
    """Approximate tokens as UTF-8 bytes / 4, with a floor of 1 for non-empty text."""

    if not text:
        return 0
    return max(1, math.ceil(len(text.encode("utf-8")) / 4))


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def latency_stats(samples_ms: Sequence[float]) -> LatencyStats:
    if not samples_ms:
        return LatencyStats(samples=0, p50_ms=0.0, p95_ms=0.0, mean_ms=0.0, min_ms=0.0, max_ms=0.0)
    return LatencyStats(
        samples=len(samples_ms),
        p50_ms=round(percentile(samples_ms, 50), 3),
        p95_ms=round(percentile(samples_ms, 95), 3),
        mean_ms=round(sum(samples_ms) / len(samples_ms), 3),
        min_ms=round(min(samples_ms), 3),
        max_ms=round(max(samples_ms), 3),
    )


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes; macOS reports bytes.
    if sys.platform == "darwin":
        return round(usage / (1024.0 * 1024.0), 3)
    return round(usage / 1024.0, 3)


def neural_deps_available() -> bool:
    return bool(
        importlib.util.find_spec("FlagEmbedding")
        or importlib.util.find_spec("sentence_transformers")
    )


def require_neural_deps() -> None:
    if not neural_deps_available():
        raise SystemExit(NEURAL_INSTALL_HINT)


def resolve_llm_credentials() -> dict[str, str]:
    api_key = (os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    api_base = (os.environ.get("LLM_API_BASE") or os.environ.get("OPENAI_API_BASE") or "").strip()
    model = (os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL") or "").strip()
    if api_key and not api_base and os.environ.get("OPENAI_API_KEY"):
        api_base = "https://api.openai.com/v1"
    if api_key and not model and os.environ.get("OPENAI_API_KEY"):
        model = "gpt-4o-mini"
    return {"api_key": api_key, "api_base": api_base, "model": model}


def require_live_llm() -> dict[str, str]:
    creds = resolve_llm_credentials()
    if not creds["api_key"] or not creds["api_base"] or not creds["model"]:
        raise SystemExit(FULL_KEY_HINT)
    return creds


def apply_profile(profile: str) -> dict[str, str]:
    if profile not in PROFILES:
        raise SystemExit(f"unknown profile {profile!r}; expected one of {', '.join(PROFILES)}")
    models = {
        "embedding": "hash-offline-1024",
        "reranker": "lexical-overlap-offline",
        "generator": "extractive",
    }
    os.environ["EMBEDDING_PROVIDER"] = "hash"
    os.environ["RERANKER_PROVIDER"] = "lexical"
    os.environ["ALLOW_REAL_MODELS"] = "false"
    if profile in {"neural", "full"}:
        require_neural_deps()
        os.environ["EMBEDDING_PROVIDER"] = "bge-m3"
        os.environ["RERANKER_PROVIDER"] = "bge-reranker-v2-m3"
        os.environ["ALLOW_REAL_MODELS"] = "true"
        models["embedding"] = "BAAI/bge-m3"
        models["reranker"] = "BAAI/bge-reranker-v2-m3"
    if profile == "full":
        creds = require_live_llm()
        os.environ["LLM_API_KEY"] = creds["api_key"]
        os.environ["LLM_API_BASE"] = creds["api_base"]
        os.environ["LLM_MODEL"] = creds["model"]
        models["generator"] = creds["model"]
    get_settings.cache_clear()
    return models


def processed_corpus_paths(processed_dir: Path = PROCESSED_DIR) -> list[Path]:
    if not processed_dir.is_dir():
        return []
    jsonl_files = sorted(path for path in processed_dir.rglob("*.jsonl") if path.is_file())
    chunk_files = sorted(path for path in processed_dir.rglob("chunks.json") if path.is_file())
    return [*jsonl_files, *chunk_files]


def resolve_corpus(
    corpus_mode: str,
    *,
    fixture_path: Path = FIXTURE_CORPUS_PATH,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[str, list[Path]]:
    if corpus_mode not in CORPUS_MODES:
        raise SystemExit(
            f"unknown corpus mode {corpus_mode!r}; expected one of {', '.join(CORPUS_MODES)}"
        )
    if corpus_mode == "fixture":
        if not fixture_path.is_file():
            raise SystemExit(f"fixture corpus not found: {fixture_path}")
        return "fixture", [fixture_path]
    paths = processed_corpus_paths(processed_dir)
    if not paths:
        raise SystemExit(
            "Processed corpus not found under data/processed/.\n"
            "Ingest official CELLAR and IISDA texts first, for example:\n"
            "  rights-rag ingest --scope all --jsonl data/processed/corpus.jsonl\n"
            "Then re-run with --corpus-mode processed."
        )
    return "processed", paths


def load_corpus_documents(paths: Sequence[Path]):
    documents = []
    chunks = []
    for path in paths:
        if path.suffix == ".jsonl":
            documents.extend(load_parsed_jsonl(path))
        elif path.name == "chunks.json":
            chunks.extend(load_index(path))
        else:
            raise SystemExit(f"unsupported corpus file: {path}")
    return documents, chunks


def build_profile_retriever(profile: str, documents, chunks):
    if profile == "offline":
        embedder = HashEmbeddingProvider()
        reranker = LexicalOverlapReranker()
    else:
        embedder = BgeM3EmbeddingProvider()
        reranker = BgeRerankerV2M3()
    if chunks and not documents:
        return retriever_from_chunks(chunks, embedder=embedder, reranker=reranker)
    if documents:
        retriever = build_retriever(documents, embedder=embedder, reranker=reranker)
        if chunks:
            retriever = retriever_from_chunks(
                [*retriever.chunks, *chunks],
                embedder=embedder,
                reranker=reranker,
            )
        return retriever
    return retriever_from_chunks(chunks, embedder=embedder, reranker=reranker)


def _limit(items: Sequence[Any], limit: int | None) -> list[Any]:
    if limit is None or limit <= 0:
        return list(items)
    return list(items[:limit])


def measure_retrieval_latency(retriever, questions) -> list[float]:
    samples: list[float] = []
    for question in questions:
        started = time.perf_counter()
        retriever.search(
            SearchQuery(
                text=question.question,
                language=question.language,  # type: ignore[arg-type]
                domain=question.domain,  # type: ignore[arg-type]
                top_k=10,
                mode=DEFAULT_MODE,
                expand_parent=True,
            )
        )
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


def measure_ask_latency(cases, *, force_extractive: bool) -> list[float]:
    from rights_rag.qa.service import ask
    from rights_rag.schemas.ask import AskRequest, ConversationTurn

    samples: list[float] = []
    for case in cases:
        history = [
            ConversationTurn(role=item["role"], text=item["text"])  # type: ignore[arg-type]
            for item in case.conversation_history
        ]
        started = time.perf_counter()
        ask(
            AskRequest(
                question=case.question,
                language=case.language,  # type: ignore[arg-type]
                clarifications=case.clarifications,
                conversation_history=history,
                force_extractive=force_extractive,
            )
        )
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


def token_cost_stats(
    *,
    input_tokens: int,
    output_tokens: int,
    queries: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> TokenCostStats:
    total = (input_tokens / 1_000_000.0) * input_price_per_1m + (
        output_tokens / 1_000_000.0
    ) * output_price_per_1m
    per_thousand = 0.0 if queries <= 0 else total * (1000.0 / queries)
    return TokenCostStats(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
        estimated_usd_total=round(total, 6),
        estimated_usd_per_1000_queries=round(per_thousand, 6),
        queries=queries,
    )


def honesty_note(profile: str) -> str:
    if profile == "offline":
        return (
            "Measured with the deterministic offline hash embedder, lexical reranker, "
            "and extractive generator. These figures are not bge-m3 / "
            "bge-reranker-v2-m3 / live-LLM results. Reproduce neural retrieval with "
            "`rights-rag benchmark --profile neural` on a machine with the optional "
            '`pip install -e ".[retrieval]"` extra, and live LLM cost with '
            "`rights-rag benchmark --profile full` after setting OPENAI_API_KEY or "
            "LLM_API_KEY."
        )
    if profile == "neural":
        return (
            "Measured with BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 plus the extractive "
            "generator. LLM token usage and USD cost stay 0.00 unless --profile full "
            "is used with a live API key."
        )
    return (
        "Measured with BAAI/bge-m3, BAAI/bge-reranker-v2-m3, and a live "
        "OpenAI-compatible LLM. Token counts are estimated from prompt and JSON "
        "output size; USD cost uses the configured per-1M token prices."
    )


def run_benchmark(
    *,
    profile: str = "offline",
    corpus_mode: str = "fixture",
    retrieval_golden: Path = RETRIEVAL_GOLDEN_PATH,
    generation_golden: Path = GENERATION_GOLDEN_PATH,
    fixture_corpus: Path = FIXTURE_CORPUS_PATH,
    processed_dir: Path = PROCESSED_DIR,
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
    limit: int | None = None,
) -> dict[str, Any]:
    models = apply_profile(profile)
    resolved_mode, corpus_paths = resolve_corpus(
        corpus_mode,
        fixture_path=fixture_corpus,
        processed_dir=processed_dir,
    )
    questions = _limit(load_golden(retrieval_golden), limit)
    cases = _limit(load_cases(generation_golden), limit)
    documents, chunks = load_corpus_documents(corpus_paths)

    index_started = time.perf_counter()
    retriever = build_profile_retriever(profile, documents, chunks)
    index_build_ms = round((time.perf_counter() - index_started) * 1000.0, 3)
    set_retriever(retriever)

    retrieval_overall = evaluate_mode(retriever, questions, DEFAULT_MODE)
    retrieval_languages = [
        evaluate_mode(
            retriever,
            [question for question in questions if question.language == language],
            DEFAULT_MODE,
            language=language,
        )
        for language in ("bg", "en")
        if any(question.language == language for question in questions)
    ]
    retrieval_samples = measure_retrieval_latency(retriever, questions)

    force_extractive = profile != "full"
    token_counter: TokenCountingProvider | None = None
    original_get_llm = get_llm_provider
    if profile == "full":
        import rights_rag.qa.generator as generator_mod

        def _counting_provider(settings=None):
            nonlocal token_counter
            inner = original_get_llm(settings)
            if inner is None:
                return None
            if token_counter is None or token_counter.inner is not inner:
                token_counter = TokenCountingProvider(inner)
            return token_counter

        generator_mod.get_llm_provider = _counting_provider  # type: ignore[assignment]
        if not llm_configured():
            raise SystemExit(FULL_KEY_HINT)

    try:
        generation_metrics, _rows = evaluate_cases(
            cases,
            force_extractive=force_extractive,
            retriever=retriever,
        )
        ask_samples = measure_ask_latency(cases, force_extractive=force_extractive)
    finally:
        if profile == "full":
            import rights_rag.qa.generator as generator_mod

            generator_mod.get_llm_provider = original_get_llm  # type: ignore[assignment]
        set_retriever(None)
        get_settings.cache_clear()

    prices_are_live = profile == "full"
    cost = token_cost_stats(
        input_tokens=0 if token_counter is None else token_counter.input_tokens,
        output_tokens=0 if token_counter is None else token_counter.output_tokens,
        queries=len(cases),
        input_price_per_1m=input_price_per_1m if prices_are_live else 0.0,
        output_price_per_1m=output_price_per_1m if prices_are_live else 0.0,
    )
    retrieval_latency = latency_stats(retrieval_samples)
    ask_latency = latency_stats(ask_samples)
    report = {
        "profile": profile,
        "corpus_mode": resolved_mode,
        "corpus_paths": [str(path) for path in corpus_paths],
        "measured_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "honesty_note": honesty_note(profile),
        "models": models,
        "retrieval": {
            "questions": retrieval_overall.questions,
            "mode": DEFAULT_MODE,
            "recall_at_1": round(retrieval_overall.recall_at_1, 6),
            "recall_at_3": round(retrieval_overall.recall_at_3, 6),
            "recall_at_5": round(retrieval_overall.recall_at_5, 6),
            "recall_at_10": round(retrieval_overall.recall_at_10, 6),
            "mrr": round(retrieval_overall.mrr, 6),
            "ndcg_at_5": round(retrieval_overall.ndcg_at_5, 6),
            "language_breakdown": {
                row.language: {
                    "questions": row.questions,
                    "recall_at_1": round(row.recall_at_1, 6),
                    "recall_at_3": round(row.recall_at_3, 6),
                    "recall_at_5": round(row.recall_at_5, 6),
                    "recall_at_10": round(row.recall_at_10, 6),
                    "mrr": round(row.mrr, 6),
                    "ndcg_at_5": round(row.ndcg_at_5, 6),
                }
                for row in retrieval_languages
            },
        },
        "generation": asdict(generation_metrics),
        "performance": {
            "index_build_ms": index_build_ms,
            "retrieval_latency": asdict(retrieval_latency),
            "ask_latency": asdict(ask_latency),
            "peak_rss_mb": peak_rss_mb(),
            "cost": asdict(cost),
        },
        "reproduce": {
            "offline": (
                "python eval/benchmark_live.py --profile offline "
                "--json-out eval/reports/offline_baseline.json "
                "--md-out eval/reports/offline_baseline.md"
            ),
            "neural": 'pip install -e ".[retrieval]" && rights-rag benchmark --profile neural',
            "full": (
                "OPENAI_API_KEY=... rights-rag benchmark --profile full "
                "--input-price-per-1m 0.15 --output-price-per-1m 0.60"
            ),
        },
    }
    # Keep SYSTEM_PROMPT referenced so token estimation stays aligned with generation.
    report["generation_prompt_tokens_estimate"] = estimate_tokens(SYSTEM_PROMPT)
    return report


def format_markdown_report(report: dict[str, Any]) -> str:
    retrieval = report["retrieval"]
    generation = report["generation"]
    performance = report["performance"]
    retrieval_latency = performance["retrieval_latency"]
    ask_latency = performance["ask_latency"]
    cost = performance["cost"]
    lines = [
        f"# Live benchmark ({report['profile']} / {report['corpus_mode']})",
        "",
        report["honesty_note"],
        "",
        f"- Measured at: `{report['measured_at']}`",
        f"- Embedding: `{report['models']['embedding']}`",
        f"- Reranker: `{report['models']['reranker']}`",
        f"- Generator: `{report['models']['generator']}`",
        f"- Retrieval questions: {retrieval['questions']}",
        f"- Generation cases: {generation['cases']}",
        "",
        "## Retrieval quality",
        "",
        "| Split | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| overall | {retrieval['recall_at_1']:.3f} | {retrieval['recall_at_3']:.3f} | "
            f"{retrieval['recall_at_5']:.3f} | {retrieval['recall_at_10']:.3f} | "
            f"{retrieval['mrr']:.3f} | {retrieval['ndcg_at_5']:.3f} |"
        ),
    ]
    for language, row in retrieval["language_breakdown"].items():
        lines.append(
            f"| {language.upper()} | {row['recall_at_1']:.3f} | {row['recall_at_3']:.3f} | "
            f"{row['recall_at_5']:.3f} | {row['recall_at_10']:.3f} | {row['mrr']:.3f} | "
            f"{row['ndcg_at_5']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Generation quality",
            "",
            "| Metric | Result |",
            "| --- | ---: |",
            f"| Citation precision | {generation['citation_precision']:.3f} |",
            f"| Fabricated citations | {generation['fabricated_citations']} |",
            f"| Abstention accuracy | {generation['abstention_accuracy']:.3f} |",
            f"| Obligations/deadlines presence | {generation['obligations_presence']:.3f} |",
            f"| Clarification accuracy | {generation['clarification_accuracy']:.3f} |",
            f"| Numeric mismatches slipped | {generation['numeric_mismatches_slipped']} |",
            "",
            "## Performance and cost",
            "",
            "| Metric | Result |",
            "| --- | ---: |",
            f"| Index build time (ms) | {performance['index_build_ms']:.3f} |",
            f"| Retrieval p50 (ms) | {retrieval_latency['p50_ms']:.3f} |",
            f"| Retrieval p95 (ms) | {retrieval_latency['p95_ms']:.3f} |",
            f"| End-to-end `/ask` p50 (ms) | {ask_latency['p50_ms']:.3f} |",
            f"| End-to-end `/ask` p95 (ms) | {ask_latency['p95_ms']:.3f} |",
            f"| Peak RSS memory (MB) | {performance['peak_rss_mb']:.3f} |",
            f"| Estimated LLM input tokens | {cost['input_tokens']} |",
            f"| Estimated LLM output tokens | {cost['output_tokens']} |",
            f"| Estimated USD / 1,000 queries | {cost['estimated_usd_per_1000_queries']:.4f} |",
            "",
            "## Reproduce",
            "",
            "```bash",
            report["reproduce"]["offline"],
            report["reproduce"]["neural"],
            report["reproduce"]["full"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(report: dict[str, Any], *, json_out: Path | None, md_out: Path | None) -> None:
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(format_markdown_report(report), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark retrieval, generation, latency, memory, and optional LLM cost",
    )
    parser.add_argument("--profile", choices=PROFILES, default="offline")
    parser.add_argument("--corpus-mode", choices=CORPUS_MODES, default="fixture")
    parser.add_argument("--retrieval-golden", type=Path, default=RETRIEVAL_GOLDEN_PATH)
    parser.add_argument("--generation-golden", type=Path, default=GENERATION_GOLDEN_PATH)
    parser.add_argument("--fixture-corpus", type=Path, default=FIXTURE_CORPUS_PATH)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--input-price-per-1m", type=float, default=0.0)
    parser.add_argument("--output-price-per-1m", type=float, default=0.0)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on golden questions/cases for smoke tests. 0 runs the full sets.",
    )
    parser.add_argument("--json-out", type=Path, help="Write the machine-readable JSON report")
    parser.add_argument("--md-out", type=Path, help="Write a Markdown table report")
    parser.add_argument("--json", action="store_true", help="Print the JSON report to stdout")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_benchmark(
        profile=args.profile,
        corpus_mode=args.corpus_mode,
        retrieval_golden=args.retrieval_golden,
        generation_golden=args.generation_golden,
        fixture_corpus=args.fixture_corpus,
        processed_dir=args.processed_dir,
        input_price_per_1m=args.input_price_per_1m,
        output_price_per_1m=args.output_price_per_1m,
        limit=args.limit or None,
    )
    write_outputs(report, json_out=args.json_out, md_out=args.md_out)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_markdown_report(report), end="")
    return report


if __name__ == "__main__":
    main()
