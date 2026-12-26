"""API and CLI coverage for retrieval search."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from rights_rag.cli import main
from rights_rag.retrieval.service import set_retriever

FIXTURES = Path(__file__).parent / "fixtures"


def test_search_endpoint_returns_ranked_parent_expanded_hits(client: TestClient) -> None:
    set_retriever(None)
    response = client.post(
        "/search",
        json={
            "query": "Искам да ми изтрият личните данни",
            "language": "bg",
            "domain": "personal_data",
            "top_k": 3,
            "mode": "hybrid_rrf",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["language"] == "bg"
    assert payload["hits"]
    articles = [hit["article"] for hit in payload["hits"]]
    assert "17" in articles
    top = payload["hits"][0]
    assert top["parent_text"]
    assert top["breadcrumb"]
    assert top["rank"] == 1


def test_search_cli_and_index_cli_round_trip(tmp_path: Path, capsys) -> None:
    jsonl_path = tmp_path / "labour.jsonl"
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
    capsys.readouterr()
    index_path = tmp_path / "chunks.json"
    main(["index", "--jsonl", str(jsonl_path), "--output", str(index_path)])
    indexed = json.loads(capsys.readouterr().out)
    assert indexed["chunks"] >= 4
    assert index_path.is_file()

    main(
        [
            "search",
            "Колко дни платен годишен отпуск имам?",
            "--index",
            str(index_path),
            "--language",
            "bg",
            "--domain",
            "labour",
            "--mode",
            "hybrid_rrf_rerank",
            "--top-k",
            "3",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["hits"]
    assert result["hits"][0]["article"] == "155"
    assert result["hits"][0]["parent_text"]
