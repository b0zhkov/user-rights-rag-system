"""Offline coverage for the live benchmark harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval.benchmark_live import (
    NEURAL_INSTALL_HINT,
    format_markdown_report,
    latency_stats,
    main,
    neural_deps_available,
    percentile,
    run_benchmark,
)

from rights_rag.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def test_percentile_and_latency_stats_cover_p50_and_p95() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 100.0]
    assert percentile(values, 50) == 3.0
    assert percentile(values, 95) > 4.0
    stats = latency_stats(values)
    assert stats.samples == 5
    assert stats.p50_ms == 3.0
    assert stats.p95_ms >= stats.p50_ms
    empty = latency_stats([])
    assert empty.p50_ms == 0.0
    assert empty.samples == 0


def test_offline_benchmark_writes_json_and_markdown(tmp_path: Path) -> None:
    json_out = tmp_path / "offline.json"
    md_out = tmp_path / "offline.md"
    report = main(
        [
            "--profile",
            "offline",
            "--limit",
            "2",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    markdown = md_out.read_text(encoding="utf-8")
    assert payload["profile"] == "offline"
    assert payload["corpus_mode"] == "fixture"
    assert payload["models"]["embedding"] == "hash-offline-1024"
    assert payload["retrieval"]["questions"] == 2
    assert payload["generation"]["cases"] == 2
    performance = payload["performance"]
    for key in (
        "index_build_ms",
        "retrieval_latency",
        "ask_latency",
        "peak_rss_mb",
        "cost",
    ):
        assert key in performance
    assert performance["retrieval_latency"]["p50_ms"] >= 0.0
    assert performance["retrieval_latency"]["p95_ms"] >= performance["retrieval_latency"]["p50_ms"]
    assert performance["ask_latency"]["p50_ms"] >= 0.0
    assert performance["ask_latency"]["p95_ms"] >= performance["ask_latency"]["p50_ms"]
    assert performance["peak_rss_mb"] > 0.0
    assert performance["cost"]["estimated_usd_per_1000_queries"] == 0.0
    assert performance["cost"]["input_tokens"] == 0
    assert "Retrieval p50" in markdown
    assert "Peak RSS memory" in markdown
    assert "rights-rag benchmark --profile neural" in markdown
    assert report["honesty_note"]
    assert "hash embedder" in format_markdown_report(payload)


def test_neural_profile_explains_missing_optional_dependencies(monkeypatch, capsys) -> None:
    monkeypatch.setattr("eval.benchmark_live.neural_deps_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        main(["--profile", "neural", "--limit", "1"])
    message = str(exc.value)
    assert 'pip install -e ".[retrieval]"' in message
    assert "bge-m3" in message
    assert NEURAL_INSTALL_HINT.splitlines()[0] in message
    assert neural_deps_available() in {True, False}


def test_full_profile_requires_an_api_key(monkeypatch) -> None:
    monkeypatch.setattr("eval.benchmark_live.neural_deps_available", lambda: True)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_BASE", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["--profile", "full", "--limit", "1"])
    assert "OPENAI_API_KEY" in str(exc.value) or "LLM_API_KEY" in str(exc.value)


def test_processed_corpus_mode_requires_ingested_files(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        run_benchmark(profile="offline", corpus_mode="processed", processed_dir=tmp_path, limit=1)
    assert "data/processed" in str(exc.value)
    assert "rights-rag ingest" in str(exc.value)


def test_cli_benchmark_offline_limit(tmp_path: Path, capsys) -> None:
    json_out = tmp_path / "cli.json"
    cli_main(
        [
            "benchmark",
            "--profile",
            "offline",
            "--limit",
            "1",
            "--json",
            "--json-out",
            str(json_out),
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["profile"] == "offline"
    assert json_out.is_file()
    assert (ROOT / "eval" / "golden_retrieval.jsonl").is_file()
