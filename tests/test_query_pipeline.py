"""Offline tests for language detection, rewriting, and clarifying questions."""

from rights_rag.qa.query_pipeline import analyze_query, classify_domain, rewrite_query


def test_detects_bulgarian_and_english() -> None:
    bg = analyze_query("Искам да ми изтрият личните данни.")
    en = analyze_query("I want my personal data deleted.")
    assert bg.language == "bg"
    assert en.language == "en"
    assert bg.domain == "personal_data"
    assert en.domain == "personal_data"


def test_classifies_four_mvp_domains_and_out_of_scope() -> None:
    assert classify_domain("Купих слушалки онлайн")[0] == "consumer"
    assert classify_domain("Отмениха ми полета")[0] == "air_passenger"
    assert classify_domain("Фирма ползва данните ми без съгласие")[0] == "personal_data"
    assert classify_domain("Колко дни платен годишен отпуск имам?")[0] == "labour"
    domain, _scores, reason = classify_domain("Как да си сменя името?")
    assert domain == "out_of_scope"
    assert reason
    assert classify_domain("What does US law say about tax refunds?")[0] == "out_of_scope"
    assert classify_domain("Как да подам жалба за кражба?")[0] == "out_of_scope"


def test_rewrites_colloquial_leave_question_and_keeps_original() -> None:
    analysis = analyze_query("шефа неще да ми пуска отпуска")
    assert analysis.language == "bg"
    assert analysis.domain == "labour"
    assert "шефа не ще да ми пуска отпуска" in analysis.rewritten_query
    assert "платен годишен отпуск" in analysis.rewritten_query
    rewritten, terms = rewrite_query(
        analysis.normalized_question,
        language="bg",
        domain="labour",
    )
    assert rewritten.startswith(analysis.normalized_question)
    assert terms


def test_asks_purchase_channel_when_return_question_omits_it() -> None:
    analysis = analyze_query("Мога ли да върна стоката?")
    assert analysis.needs_clarification
    assert analysis.clarifying_questions[0].id == "purchase_channel"
    assert "онлайн" in analysis.clarifying_questions[0].question
    clarified = analyze_query(
        "Мога ли да върна стоката?",
        clarifications={"purchase_channel": "online"},
    )
    assert not clarified.needs_clarification


def test_does_not_ask_channel_when_online_purchase_is_stated() -> None:
    analysis = analyze_query("Купих си слушалки онлайн и искам да ги върна след 10 дни.")
    assert not analysis.needs_clarification


def test_asks_eu_scope_for_unspecified_flight_delay() -> None:
    analysis = analyze_query("My flight was delayed by several hours. What am I entitled to?")
    assert analysis.domain == "air_passenger"
    assert analysis.clarifying_questions[0].id == "eu_scope"
    sofia = analyze_query("My flight from Sofia was cancelled. Am I entitled to compensation?")
    assert not sofia.needs_clarification


def test_extracts_explicit_bulgarian_citation() -> None:
    analysis = analyze_query("Какво казва чл. 50 ЗЗП?")
    assert analysis.explicit_citations
    assert analysis.explicit_citations[0].article == "50"
    assert analysis.explicit_citations[0].document_slug == "bg-zzp"
    assert analysis.domain == "consumer"
