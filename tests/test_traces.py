"""Privacy-safe trace store and GET /traces."""

from fastapi.testclient import TestClient

from rights_rag.observability.privacy import sanitize_trace_text
from rights_rag.observability.traces import TraceStore, get_trace_store, reset_trace_store
from rights_rag.retrieval.service import set_retriever
from rights_rag.schemas.traces import TraceRecord


def test_sanitize_trace_text_redacts_and_truncates() -> None:
    raw = "Please email me at ada@example.com or call +359 888 123 456 about EGN 1234567890. " + (
        "x" * 200
    )
    cleaned = sanitize_trace_text(raw, limit=80)
    assert "ada@example.com" not in cleaned
    assert "1234567890" not in cleaned
    assert "[redacted-email]" in cleaned
    assert cleaned.endswith("…")
    assert len(cleaned) <= 80


def test_trace_store_is_bounded_and_newest_first() -> None:
    store = TraceStore(capacity=2)
    for index in range(3):
        store.add(
            TraceRecord(
                id=str(index),
                recorded_at="2026-12-26T00:00:00Z",
                question_preview=f"q{index}",
                rewritten_query_preview=f"q{index}",
                language="en",
                domain="labour",
                retrieval_mode="hybrid_rrf",
                generator_mode="extractive",
                retrieved_citation_count=1,
                verified_citation_count=1,
            )
        )
    recent = store.list_recent()
    assert [item.id for item in recent] == ["2", "1"]
    assert len(store) == 2


def test_ask_records_privacy_safe_trace_without_headers(client: TestClient) -> None:
    set_retriever(None)
    reset_trace_store()
    response = client.post(
        "/ask",
        json={
            "question": "Write to me at hidden.user@example.com about deleting my personal data.",
            "force_extractive": True,
        },
        headers={"Authorization": "Bearer secret-token", "X-User-Email": "hidden.user@example.com"},
    )
    assert response.status_code == 200
    traces = client.get("/traces").json()["traces"]
    assert len(traces) == 1
    preview = traces[0]["question_preview"]
    assert "hidden.user@example.com" not in preview
    assert "[redacted-email]" in preview
    blob = str(traces[0])
    assert "secret-token" not in blob
    assert "Authorization" not in blob
    assert traces[0]["latency_ms"]["total"] >= 0
    assert traces[0]["verified_citation_count"] >= 1


def test_traces_endpoint_honours_limit(client: TestClient) -> None:
    set_retriever(None)
    reset_trace_store()
    for question in (
        "I want my personal data deleted.",
        "How many days of paid annual leave do I have?",
    ):
        asked = client.post("/ask", json={"question": question, "force_extractive": True})
        assert asked.status_code == 200
    limited = client.get("/traces", params={"limit": 1}).json()
    assert limited["count"] == 1
    assert limited["capacity"] == 50
    assert get_trace_store().list_recent()[0].question_preview.startswith("How many days")
