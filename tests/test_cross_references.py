"""Curated EU ↔ Bulgarian cross-reference registry and answer attachment."""

from fastapi.testclient import TestClient

from rights_rag.legal.cross_references import (
    corpus_article_pairs,
    load_cross_reference_registry,
    lookup_national_reference,
    match_query_aliases,
)
from rights_rag.observability.traces import reset_trace_store
from rights_rag.qa.query_pipeline import analyze_query, classify_domain
from rights_rag.qa.service import ask
from rights_rag.retrieval.service import set_retriever
from rights_rag.schemas.ask import AskRequest


def test_registry_loads_offline_and_forbids_lex_bg_scraping() -> None:
    registry = load_cross_reference_registry()
    assert registry.schema_version == 1
    assert "lex.bg" in registry.source_policy
    assert "Do not scrape lex.bg" in registry.source_policy
    ids = {act["id"] for act in registry.acts}
    assert {
        "eu-dir-2011-83",
        "eu-dir-2019-771",
        "eu-reg-gdpr",
        "eu-reg-261-2004",
        "bg-labour-code",
    } <= ids


def test_verified_article_mappings_match_the_curated_statute_pairs() -> None:
    withdrawal = lookup_national_reference(document_slug="eu-dir-2011-83", article="9")
    assert withdrawal is not None
    assert withdrawal.relationship == "transposes_directive"
    assert withdrawal.provision_bg == "ЗЗП, чл. 50"
    assert withdrawal.authority_url == "https://www.kzp.bg"

    exercise = lookup_national_reference(celex="02011L0083-20260927", article="11")
    assert exercise is not None
    assert exercise.provision_bg == "ЗЗП, чл. 52"

    refund = lookup_national_reference(celex="32011L0083", article="13")
    assert refund is not None
    assert refund.provision_en.endswith("Art. 54")

    returns = lookup_national_reference(document_slug="eu-dir-2011-83", article="14")
    assert returns is not None
    assert returns.provision_bg == "ЗЗП, чл. 55"

    guarantee = lookup_national_reference(document_slug="eu-dir-2019-771", article="10")
    assert guarantee is not None
    assert guarantee.provision_bg == "ЗПЦСЦУПС, чл. 31"
    burden = lookup_national_reference(document_slug="eu-dir-2019-771", article="11")
    assert burden is not None
    assert burden.national_article == "32"
    remedies = lookup_national_reference(document_slug="eu-dir-2019-771", article="13")
    assert remedies is not None
    assert remedies.provision_bg == "ЗПЦСЦУПС, чл. 33–36"

    erasure = lookup_national_reference(document_slug="eu-reg-gdpr", article="17")
    assert erasure is not None
    assert erasure.relationship == "supplements_regulation"
    assert erasure.directly_applicable is True
    assert erasure.provision_bg == "ЗЗЛД, чл. 38"
    assert "6 месеца" in erasure.note_bg
    assert erasure.authority_url == "https://www.cpdp.bg"

    cancellation = lookup_national_reference(celex="02004R0261-20050217", article="5")
    assert cancellation is not None
    assert cancellation.directly_applicable is True
    assert cancellation.act_short_bg == "ЗГВ"
    assert cancellation.authority_url == "https://www.caa.bg"

    leave = lookup_national_reference(document_slug="bg-labour-code", article="155")
    assert leave is not None
    assert leave.relationship == "national_enforcement"
    assert leave.authority_url == "https://gli.government.bg"


def test_registry_covers_every_corpus_act_and_article() -> None:
    pairs = corpus_article_pairs()
    assert pairs
    missing: list[tuple[str, str]] = []
    for slug, article, celex in pairs:
        reference = lookup_national_reference(
            document_slug=slug,
            celex=celex,
            article=article,
        )
        if reference is None:
            missing.append((slug, article))
            continue
        assert reference.authority_bg
        assert reference.authority_en
        assert reference.authority_url.startswith("https://")
        if reference.national_article:
            assert reference.national_article[0].isdigit()
    assert missing == []


def test_unmapped_corpus_articles_do_not_invent_bulgarian_article_numbers() -> None:
    omitted_info = lookup_national_reference(document_slug="eu-dir-2011-83", article="10")
    assert omitted_info is not None
    assert omitted_info.national_article is None
    assert "чл." not in omitted_info.provision_bg

    repair = lookup_national_reference(document_slug="eu-dir-2019-771", article="14")
    assert repair is not None
    assert repair.national_article is None


def test_grounded_answers_attach_national_references_for_verified_citations() -> None:
    set_retriever(None)
    response = ask(
        AskRequest(
            question="Искам да ми изтрият личните данни.",
            force_extractive=True,
        )
    )
    assert response.answer.abstained is False
    assert response.answer.citations
    assert response.answer.national_references
    assert response.trace.national_reference_count == len(response.answer.national_references)
    cited_articles = {citation.article for citation in response.answer.citations}
    attached_articles = {
        reference.source_article for reference in response.answer.national_references
    }
    assert attached_articles <= cited_articles
    assert any(
        reference.authority_url == "https://www.cpdp.bg"
        for reference in response.answer.national_references
    )


def test_consumer_withdrawal_answer_maps_directive_to_zzp() -> None:
    set_retriever(None)
    response = ask(
        AskRequest(
            question="Купих си слушалки онлайн и искам да ги върна след 10 дни.",
            force_extractive=True,
        )
    )
    assert response.answer.abstained is False
    provisions = {reference.provision_bg for reference in response.answer.national_references}
    assert provisions & {"ЗЗП, чл. 50", "ЗЗП, чл. 55", "ЗЗП, чл. 54"}
    assert all(
        reference.authority_url == "https://www.kzp.bg"
        for reference in response.answer.national_references
    )


def test_abstention_and_clarification_do_not_attach_national_references() -> None:
    set_retriever(None)
    abstained = ask(AskRequest(question="Как да си сменя името?", force_extractive=True))
    assert abstained.answer.abstained is True
    assert abstained.answer.national_references == []
    assert abstained.trace.national_reference_count == 0

    clarifying = ask(AskRequest(question="Мога ли да върна стоката?", force_extractive=True))
    assert clarifying.answer.clarifying_questions
    assert clarifying.answer.national_references == []
    assert clarifying.trace.national_reference_count == 0


def test_bulgarian_statute_aliases_route_to_the_matching_domain() -> None:
    assert classify_domain("КЗЛД")[0] == "personal_data"
    assert classify_domain("ЗПЦСЦУПС")[0] == "consumer"
    assert classify_domain("ГД ГВА")[0] == "air_passenger"
    zzp = analyze_query("ЗЗП чл. 50")
    assert zzp.domain == "consumer"
    assert zzp.explicit_citations
    assert zzp.explicit_citations[0].article == "50"
    assert zzp.explicit_citations[0].document_slug == "bg-zzp"
    sale = analyze_query("Какво казва ЗПЦСЦУПС чл. 31?")
    assert sale.domain == "consumer"
    assert "2019/771" in sale.rewritten_query or "Directive 2019/771" in sale.rewritten_query
    assert sale.explicit_citations
    assert sale.explicit_citations[0].document_slug == "eu-dir-2019-771"
    assert sale.explicit_citations[0].article == "10"
    aliases = match_query_aliases("Искам да сезирам КЗЛД")
    assert aliases
    assert aliases[0].domain == "personal_data"


def test_ask_api_and_traces_expose_national_reference_count(client: TestClient) -> None:
    set_retriever(None)
    reset_trace_store()
    response = client.post(
        "/ask",
        json={
            "question": "My flight from Sofia was cancelled. Am I entitled to compensation?",
            "force_extractive": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"]["abstained"] is False
    assert payload["answer"]["national_references"]
    assert payload["trace"]["national_reference_count"] == len(
        payload["answer"]["national_references"]
    )
    traces = client.get("/traces").json()["traces"]
    assert traces[0]["national_reference_count"] == payload["trace"]["national_reference_count"]
    blob = str(traces[0])
    assert "national_references" not in blob
