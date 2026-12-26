"""CLI smoke tests for dry-run ingestion."""

import json
from pathlib import Path

from rights_rag.cli import main

FIXTURES = Path(__file__).parent / "fixtures"


def test_ingest_cli_dry_run_writes_jsonl(tmp_path: Path, capsys) -> None:
    jsonl_path = tmp_path / "out.jsonl"
    main(
        [
            "ingest",
            "--scope",
            "bg",
            "--dry-run",
            "--jsonl",
            str(jsonl_path),
            "--bg-file",
            f"bg-labour-code={FIXTURES / 'bg' / 'labour_code_excerpt.txt'}",
            "--raw-root",
            str(tmp_path / "raw"),
        ]
    )
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["dry_run"] is True
    assert summary["articles"] >= 4
    assert jsonl_path.is_file()
