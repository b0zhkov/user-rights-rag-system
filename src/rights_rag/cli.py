"""Command-line entry point for serving the API and running ingestion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rights_rag.api.app import run as run_api
from rights_rag.db.session import session_scope
from rights_rag.ingestion.loader import IngestError, ingest
from rights_rag.ingestion.store import PostgresLegalStore


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rights-rag")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Run the FastAPI application")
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

    args = parser.parse_args(argv)
    args.func(args)


def _serve(_args: argparse.Namespace) -> None:
    run_api()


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
