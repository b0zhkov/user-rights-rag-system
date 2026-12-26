"""Multi-turn conversation contextualization and privacy-safe traces."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rights_rag.observability.traces import reset_trace_store
from rights_rag.qa.query_pipeline import analyze_query, contextualize_query
from rights_rag.qa.service import ask
from rights_rag.retrieval.service import set_retriever
from rights_rag.schemas.ask import AskRequest, ConversationTurn


def test_conversation_history_is_bounded() -> None:
    turns = [
        ConversationTurn(role="user" if index % 2 == 0 else "assistant", text=f"turn {index}")
        for index in range(6)
    ]
    request = AskRequest(question="online", conversation_history=turns)
    assert len(request.conversation_history) == 6
    too_many = [*turns, ConversationTurn(role="user", text="extra")]
    with pytest.raises(ValidationError):
        AskRequest(question="online", conversation_history=too_many)
    with pytest.raises(ValidationError):
        ConversationTurn(role="user", text="x" * 801)


def test_contextualizer_merges_short_followup_with_prior_intent() -> None:
    history = [
        ConversationTurn(role="user", text="Can I return a jacket?"),
        ConversationTurn(
            role="assistant",
            text="Did you buy the goods online (distance contract) or in a physical shop?",
        ),
    ]
    merged = contextualize_query("I bought it online 10 days ago", history)
    assert merged.used_history is True
    assert merged.turns_used == 2
    assert "Can I return a jacket?" in merged.query
    assert "online" in merged.query

    standalone = contextualize_query("I want my personal data deleted.", history)
    assert standalone.used_history is False
    assert standalone.query == "I want my personal data deleted."


def test_followup_resolves_purchase_channel_without_reasking() -> None:
    first = analyze_query("Can I return a jacket?")
    assert first.domain == "consumer"
    assert first.needs_clarification
    assert first.clarifying_questions[0].id == "purchase_channel"

    history = [
        ConversationTurn(role="user", text="Can I return a jacket?"),
        ConversationTurn(role="assistant", text=first.clarifying_questions[0].question),
    ]
    second = analyze_query("I bought it online 10 days ago", conversation_history=history)
    assert second.history_turns_used == 2
    assert "return a jacket" in second.contextualized_query.casefold()
    assert second.domain == "consumer"
    assert not second.needs_clarification

    bg_first = analyze_query("Мога ли да върна якето?")
    assert bg_first.needs_clarification
    bg_history = [
        ConversationTurn(role="user", text="Мога ли да върна якето?"),
        ConversationTurn(role="assistant", text=bg_first.clarifying_questions[0].question),
    ]
    bg_second = analyze_query(
        "купих го онлайн, но минаха 20 дни",
        conversation_history=bg_history,
    )
    assert bg_second.domain == "consumer"
    assert not bg_second.needs_clarification


def test_followup_resolves_eu_flight_scope() -> None:
    first = analyze_query("My flight was delayed by several hours. What am I entitled to?")
    assert first.needs_clarification
    history = [
        ConversationTurn(
            role="user",
            text="My flight was delayed by several hours. What am I entitled to?",
        ),
        ConversationTurn(role="assistant", text=first.clarifying_questions[0].question),
    ]
    second = analyze_query(
        "It was an EU flight delayed by 4 hours",
        conversation_history=history,
    )
    assert second.domain == "air_passenger"
    assert not second.needs_clarification
    assert second.history_turns_used == 2


def test_multiturn_ask_answers_withdrawal_after_online_fact() -> None:
    set_retriever(None)
    first = ask(AskRequest(question="Can I return a jacket?", force_extractive=True))
    assert first.answer.clarifying_questions
    history = [
        ConversationTurn(role="user", text="Can I return a jacket?"),
        ConversationTurn(role="assistant", text=first.clarifying[0].question),
    ]
    second = ask(
        AskRequest(
            question="I bought it online 10 days ago",
            conversation_history=history,
            force_extractive=True,
        )
    )
    assert second.trace.history_turns_used == 2
    assert second.answer.domain == "consumer"
    assert second.answer.clarifying_questions == []
    assert second.answer.abstained is False
    blob = " ".join(
        [
            second.answer.short_answer,
            *[item.text for item in second.answer.rights],
            *[item.text for item in second.answer.obligations_and_deadlines],
            *[item.deadline or "" for item in second.answer.obligations_and_deadlines],
        ]
    ).casefold()
    assert "14" in blob
    cited = {citation.article for citation in second.answer.citations}
    assert cited & {"9", "14", "50"}


def test_traces_do_not_leak_conversation_history_text(client: TestClient) -> None:
    set_retriever(None)
    reset_trace_store()
    secret = "UNIQUE_HISTORY_TOKEN_JACKET_ONLINE_ZXQ"
    first = client.post(
        "/ask",
        json={"question": "Can I return a jacket?", "force_extractive": True},
    )
    assert first.status_code == 200
    follow = client.post(
        "/ask",
        json={
            "question": "I bought it online 10 days ago",
            "force_extractive": True,
            "conversation_history": [
                {"role": "user", "text": f"Can I return a jacket? {secret}"},
                {"role": "assistant", "text": f"Did you buy online? {secret}"},
            ],
        },
    )
    assert follow.status_code == 200
    payload = follow.json()
    assert payload["trace"]["history_turns_used"] == 2
    traces = client.get("/traces").json()["traces"]
    blob = str(traces)
    assert secret not in blob
    assert "conversation_history" not in blob
    latest = traces[0]
    assert latest["history_turns_used"] == 2
    assert latest["rewritten_query_preview"] == "[contextualized]"
    assert "numeric_claims_checked" in latest
    assert "numeric_mismatches_dropped" in latest
