"""API and CLI coverage for grounded /ask answers."""

from fastapi.testclient import TestClient

from rights_rag.cli import main
from rights_rag.constants import DISCLAIMER_BG, DISCLAIMER_EN
from rights_rag.retrieval.service import set_retriever


def test_ask_endpoint_returns_verified_structured_answer(client: TestClient) -> None:
    set_retriever(None)
    response = client.post(
        "/ask",
        json={
            "question": "Искам да ми изтрият личните данни.",
            "force_extractive": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    answer = payload["answer"]
    trace = payload["trace"]
    assert answer["language"] == "bg"
    assert answer["domain"] == "personal_data"
    assert answer["abstained"] is False
    assert answer["insufficient_basis"] is False
    assert answer["rights"]
    assert answer["citations"]
    assert answer["citations"][0]["quote"]
    assert answer["disclaimer"] == DISCLAIMER_BG
    assert answer["suggested_followups"]
    assert trace["rewritten_query"]
    assert trace["retrieval_mode"] == "hybrid_rrf"
    assert trace["verified_citation_count"] >= 1
    assert trace["verified_citation_count"] <= trace["retrieved_citation_count"]
    assert "generation" in trace["latency_ms"]
    assert "verification" in trace["latency_ms"]
    assert "numeric_claims_checked" in trace
    assert "numeric_mismatches_dropped" in trace
    assert trace["history_turns_used"] == 0
    assert answer["national_references"]
    assert trace["national_reference_count"] == len(answer["national_references"])


def test_ask_endpoint_asks_clarifying_question_when_channel_missing(client: TestClient) -> None:
    set_retriever(None)
    response = client.post(
        "/ask",
        json={"question": "Can I return the goods?", "force_extractive": True},
    )
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert answer["language"] == "en"
    assert answer["clarifying_questions"]
    assert "online" in answer["clarifying_questions"][0].lower()
    assert answer["disclaimer"] == DISCLAIMER_EN


def test_ask_endpoint_abstains_on_out_of_scope_question(client: TestClient) -> None:
    set_retriever(None)
    response = client.post(
        "/ask",
        json={"question": "How do I change my name?", "force_extractive": True},
    )
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert answer["abstained"] is True
    assert answer["domain"] == "out_of_scope"
    assert answer["rights"] == []
    assert answer["citations"] == []
    assert answer["abstention_reason"] == "out_of_scope"


def test_ask_cli_prints_verified_json(capsys) -> None:
    set_retriever(None)
    main(["ask", "Колко дни платен годишен отпуск имам?", "--extractive"])
    captured = capsys.readouterr()
    assert '"abstained": false' in captured.out
    assert '"domain": "labour"' in captured.out
    assert "155" in captured.out or "156" in captured.out
