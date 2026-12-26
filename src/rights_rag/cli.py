"""Command-line entry point for serving the API, retrieval, and grounded Q&A."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rights_rag.api.app import run as run_api
from rights_rag.config import get_settings
from rights_rag.db.session import session_scope
from rights_rag.ingestion.freshness import FreshnessError, check_updates, format_report
from rights_rag.ingestion.loader import IngestError, ingest
from rights_rag.ingestion.store import PostgresLegalStore
from rights_rag.qa.service import ask as run_ask
from rights_rag.retrieval.embeddings import get_embedding_provider
from rights_rag.retrieval.index import (
    build_retriever,
    index_jsonl,
    load_index,
    load_parsed_jsonl,
    retriever_from_chunks,
    save_index,
)
from rights_rag.retrieval.lexical import detect_language
from rights_rag.retrieval.models import SearchQuery
from rights_rag.retrieval.postgres import documents_from_session, index_session
from rights_rag.retrieval.service import load_default_retriever
from rights_rag.schemas.ask import AskRequest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rights-rag")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser(
        "serve",
        help="Run the FastAPI demo UI and API with uvicorn",
    )
    serve.add_argument("--host", help="Bind address. Defaults to API_HOST or 0.0.0.0.")
    serve.add_argument(
        "--port",
        type=int,
        help="Bind port. Defaults to PORT, API_PORT, or 8000.",
    )
    serve.add_argument(
        "--reload",
        action="store_true",
        help="Reload on code changes. Off by default so the demo starts in one command.",
    )
    serve.set_defaults(func=_serve)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Fetch, parse, and load EU and Bulgarian legal texts",
    )
    ingest_parser.add_argument(
        "--scope",
        choices=("all", "eu", "bg"),
        default="all",
        help="Which corpus to ingest.",
    )
    ingest_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and report without writing to PostgreSQL.",
    )
    ingest_parser.add_argument(
        "--jsonl",
        type=Path,
        help="Write parsed documents and provisions to a JSONL file.",
    )
    ingest_parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore the local CELLAR cache and download again.",
    )
    ingest_parser.add_argument(
        "--celex",
        action="append",
        default=[],
        help="Limit EU ingestion to one or more CELEX identifiers.",
    )
    ingest_parser.add_argument(
        "--bg-file",
        action="append",
        default=[],
        metavar="SLUG=PATH",
        help="Local official Bulgarian file for a registry document slug.",
    )
    ingest_parser.add_argument(
        "--raw-root",
        type=Path,
        help="Override the raw snapshot directory.",
    )
    ingest_parser.set_defaults(func=_ingest)

    index_parser = subparsers.add_parser(
        "index",
        help="Chunk parsed provisions and build a retrieval index",
    )
    index_parser.add_argument(
        "--jsonl",
        type=Path,
        help="Parsed Phase 1 JSONL export to chunk and index.",
    )
    index_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/index/chunks.json"),
        help="Where to write the in-memory chunk index.",
    )
    index_parser.add_argument(
        "--database",
        action="store_true",
        help="Read provisions from PostgreSQL and write chunk rows with FTS/vectors.",
    )
    index_parser.add_argument(
        "--provider",
        default="hash",
        help="Embedding provider: hash (offline) or bge-m3.",
    )
    index_parser.set_defaults(func=_index)

    search_parser = subparsers.add_parser("search", help="Search indexed legal provisions")
    search_parser.add_argument("query", help="Everyday question in Bulgarian or English.")
    search_parser.add_argument(
        "--index", type=Path, help="Chunk index JSON produced by rights-rag index."
    )
    search_parser.add_argument(
        "--jsonl", type=Path, help="Parsed JSONL corpus to search without a saved index."
    )
    search_parser.add_argument(
        "--mode",
        choices=("bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_rerank"),
        default="hybrid_rrf",
    )
    search_parser.add_argument("--language", choices=("bg", "en"))
    search_parser.add_argument(
        "--domain", choices=("consumer", "air_passenger", "personal_data", "labour")
    )
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument(
        "--as-of", help="ISO date for the version in force, e.g. 2026-12-26."
    )
    search_parser.set_defaults(func=_search)

    ask_parser = subparsers.add_parser(
        "ask",
        help="Answer an everyday legal question with verified citations",
    )
    ask_parser.add_argument("question", help="Everyday question in Bulgarian or English.")
    ask_parser.add_argument("--language", choices=("bg", "en"))
    ask_parser.add_argument(
        "--domain", choices=("consumer", "air_passenger", "personal_data", "labour")
    )
    ask_parser.add_argument(
        "--mode",
        choices=("bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_rerank"),
        default="hybrid_rrf",
    )
    ask_parser.add_argument("--top-k", type=int, default=8)
    ask_parser.add_argument(
        "--extractive",
        action="store_true",
        help="Force the deterministic grounded fallback even if an LLM key is set.",
    )
    ask_parser.add_argument(
        "--clarify",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Optional clarification, e.g. purchase_channel=online.",
    )
    ask_parser.set_defaults(func=_ask)

    updates_parser = subparsers.add_parser(
        "check-updates",
        help="Compare recorded EU versions with CELLAR SPARQL consolidated lists",
    )
    updates_parser.add_argument(
        "--offline",
        action="store_true",
        help="Use the bundled CELLAR snapshot instead of querying SPARQL.",
    )
    updates_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the freshness report as JSON.",
    )
    updates_parser.add_argument(
        "--snapshot",
        type=Path,
        help="Override the offline snapshot path.",
    )
    updates_parser.set_defaults(func=_check_updates)

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run the live retrieval/generation benchmark with latency and cost telemetry",
    )
    benchmark_parser.add_argument(
        "--profile",
        choices=("offline", "neural", "full"),
        default="offline",
        help="offline (default), neural bge-m3, or full neural + live LLM.",
    )
    benchmark_parser.add_argument(
        "--corpus-mode",
        choices=("fixture", "processed"),
        default="fixture",
        help="fixture excerpt corpus (default) or ingested data/processed chunks.",
    )
    benchmark_parser.add_argument("--input-price-per-1m", type=float, default=0.0)
    benchmark_parser.add_argument("--output-price-per-1m", type=float, default=0.0)
    benchmark_parser.add_argument("--json-out", type=Path, help="Write the JSON report.")
    benchmark_parser.add_argument("--md-out", type=Path, help="Write the Markdown report.")
    benchmark_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the JSON report instead of Markdown.",
    )
    benchmark_parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on golden questions/cases. 0 runs the full sets.",
    )
    benchmark_parser.set_defaults(func=_benchmark)

    args = parser.parse_args(argv)
    args.func(args)


def _serve(args: argparse.Namespace) -> None:
    settings = get_settings()
    host = args.host or settings.api_host
    port = args.port or settings.api_port
    print(
        f"Serving the bilingual demo at http://{host}:{port}/ "
        "(zero API keys; offline corpus if Postgres is unavailable).",
        file=sys.stderr,
    )
    run_api(host=host, port=port, reload=bool(args.reload))


def _ingest(args: argparse.Namespace) -> None:
    bg_files = _parse_bg_files(args.bg_file)
    try:
        if args.dry_run:
            result = ingest(
                scope=args.scope,
                dry_run=True,
                jsonl_path=args.jsonl,
                refresh=args.refresh,
                celex_filter=set(args.celex) or None,
                bg_files=bg_files,
                raw_root=args.raw_root,
            )
        else:
            with session_scope() as session:
                result = ingest(
                    scope=args.scope,
                    dry_run=False,
                    jsonl_path=args.jsonl,
                    refresh=args.refresh,
                    celex_filter=set(args.celex) or None,
                    bg_files=bg_files,
                    raw_root=args.raw_root,
                    store=PostgresLegalStore(session),
                )
    except IngestError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc

    summary = {
        "documents": len(result.documents),
        "articles": sum(document.article_count() for document in result.documents),
        "provisions": sum(len(document.provisions) for document in result.documents),
        "versions_written": result.stats.versions_written,
        "versions_unchanged": result.stats.versions_unchanged,
        "errors": result.errors,
        "jsonl": str(result.jsonl_path) if result.jsonl_path else None,
        "dry_run": bool(args.dry_run),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if result.errors and not result.documents:
        raise SystemExit(1)


def _index(args: argparse.Namespace) -> None:
    settings = get_settings()
    allow_real = args.provider not in {"hash", "offline"}
    if args.database:
        embedder = get_embedding_provider(args.provider, allow_real_model=allow_real)
        with session_scope() as session:
            written = index_session(session, embedder)
        print(json.dumps({"chunks_written": written, "backend": "postgresql"}, indent=2))
        return

    if args.jsonl:
        chunks = index_jsonl(args.jsonl, output_path=args.output)
    else:
        try:
            with session_scope() as session:
                documents = documents_from_session(session)
        except Exception as exc:
            raise SystemExit(
                "no --jsonl provided and PostgreSQL is unavailable; "
                "pass --jsonl from rights-rag ingest --jsonl"
            ) from exc
        retriever = build_retriever(
            documents,
            embedding_provider=args.provider,
            allow_real_models=allow_real or settings.allow_real_models,
        )
        chunks = retriever.chunks
        save_index(chunks, args.output)
    print(
        json.dumps(
            {
                "chunks": len(chunks),
                "output": str(args.output),
                "provider": args.provider,
            },
            indent=2,
        )
    )


def _search(args: argparse.Namespace) -> None:
    if args.index:
        retriever = retriever_from_chunks(load_index(args.index))
    elif args.jsonl:
        retriever = build_retriever(load_parsed_jsonl(args.jsonl))
    else:
        retriever = load_default_retriever()
    language = args.language or detect_language(args.query)
    as_of = None
    if args.as_of:
        from datetime import date

        as_of = date.fromisoformat(args.as_of)
    hits = retriever.search(
        SearchQuery(
            text=args.query,
            language=language,
            domain=args.domain,
            as_of=as_of,
            top_k=args.top_k,
            mode=args.mode,
        )
    )
    payload = [
        {
            "rank": hit.rank,
            "score": round(hit.score, 6),
            "act": hit.chunk.act_title,
            "article": hit.chunk.article,
            "paragraph": hit.chunk.paragraph,
            "breadcrumb": hit.chunk.breadcrumb,
            "version": hit.chunk.version_label,
            "matched_text": hit.matched_text,
            "parent_text": hit.parent_text,
        }
        for hit in hits
    ]
    print(
        json.dumps(
            {"query": args.query, "language": language, "hits": payload},
            ensure_ascii=False,
            indent=2,
        )
    )


def _ask(args: argparse.Namespace) -> None:
    clarifications: dict[str, str] = {}
    for value in args.clarify:
        if "=" not in value:
            raise SystemExit(f"invalid --clarify value {value!r}; expected KEY=VALUE")
        key, raw = value.split("=", 1)
        clarifications[key] = raw
    response = run_ask(
        AskRequest(
            question=args.question,
            language=args.language,
            domain=args.domain,
            clarifications=clarifications,
            mode=args.mode,
            top_k=args.top_k,
            force_extractive=bool(args.extractive),
        )
    )
    print(json.dumps(response.model_dump(mode="json"), ensure_ascii=False, indent=2))


def _benchmark(args: argparse.Namespace) -> None:
    benchmark_main = _load_benchmark_main()
    argv = [
        "--profile",
        args.profile,
        "--corpus-mode",
        args.corpus_mode,
        "--input-price-per-1m",
        str(args.input_price_per_1m),
        "--output-price-per-1m",
        str(args.output_price_per_1m),
        "--limit",
        str(args.limit),
    ]
    if args.json_out is not None:
        argv.extend(["--json-out", str(args.json_out)])
    if args.md_out is not None:
        argv.extend(["--md-out", str(args.md_out)])
    if args.json:
        argv.append("--json")
    benchmark_main(argv)


def _load_benchmark_main():
    try:
        from eval.benchmark_live import main as benchmark_main

        return benchmark_main
    except ImportError:
        pass
    for root in _benchmark_roots():
        candidate = root / "eval" / "benchmark_live.py"
        if candidate.is_file():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from eval.benchmark_live import main as benchmark_main

            return benchmark_main
    raise SystemExit(
        "eval/benchmark_live.py was not found. Run rights-rag benchmark from a repository checkout."
    )


def _benchmark_roots() -> list[Path]:
    here = Path(__file__).resolve()
    roots = [Path.cwd(), here.parents[2], here.parents[3]]
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def _check_updates(args: argparse.Namespace) -> None:
    try:
        report = check_updates(offline=bool(args.offline), snapshot_path=args.snapshot)
    except FreshnessError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return
    print(format_report(report), end="")


def _parse_bg_files(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"invalid --bg-file value {value!r}; expected SLUG=PATH")
        slug, raw_path = value.split("=", 1)
        parsed[slug] = Path(raw_path)
    return parsed


if __name__ == "__main__":
    main()
