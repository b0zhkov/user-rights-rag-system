"""Claim-level numeric, deadline, and amount extraction and verification."""

from rights_rag.qa.generator import generate_extractive_answer
from rights_rag.qa.numeric import extract_numeric_claims
from rights_rag.qa.query_pipeline import analyze_query
from rights_rag.qa.service import ask
from rights_rag.qa.verifier import verify_answer
from rights_rag.retrieval.models import SearchQuery
from rights_rag.retrieval.service import get_retriever, set_retriever
from rights_rag.schemas.answer import Citation, ObligationDeadline, RightsStatement
from rights_rag.schemas.ask import AskRequest


def _consumer_hits(question: str, language: str):
    set_retriever(None)
    analysis = analyze_query(question, language=language, domain="consumer")  # type: ignore[arg-type]
    hits = get_retriever().search(
        SearchQuery(
            text=analysis.rewritten_query,
            language=language,  # type: ignore[arg-type]
            domain="consumer",
            top_k=8,
            mode="hybrid_rrf",
        )
    )
    return analysis, hits


def _air_hits(question: str, language: str):
    set_retriever(None)
    analysis = analyze_query(question, language=language, domain="air_passenger")  # type: ignore[arg-type]
    hits = get_retriever().search(
        SearchQuery(
            text=analysis.rewritten_query,
            language=language,  # type: ignore[arg-type]
            domain="air_passenger",
            top_k=8,
            mode="hybrid_rrf",
        )
    )
    return analysis, hits


def _citation_from_hit(hit, language: str) -> Citation:
    chunk = hit.chunk
    return Citation(
        act=chunk.act_title,
        article=chunk.article,
        paragraph=chunk.paragraph,
        version=chunk.version_label,
        language=language,  # type: ignore[arg-type]
        quote=(hit.matched_text or chunk.text)[:240],
        document_slug=chunk.document_slug,
        celex=chunk.celex,
        provision_id=chunk.chunk_id,
    )


def test_extracts_bulgarian_and_english_durations_money_and_distance() -> None:
    bg = extract_numeric_claims(
        "Срокът е 14 дни, обезщетение 250 евро и полет до 1500 км, плюс 20 работни дни отпуск."
    )
    en = extract_numeric_claims(
        "You have 14 days, EUR 250 compensation, and flights of 1500 kilometres or less."
    )
    bg_keys = {claim.key for claim in bg}
    en_keys = {claim.key for claim in en}
    assert (14.0, "day") in bg_keys
    assert (250.0, "EUR") in bg_keys
    assert (1500.0, "km") in bg_keys
    assert (20.0, "day") in bg_keys
    assert (14.0, "day") in en_keys
    assert (250.0, "EUR") in en_keys
    assert (1500.0, "km") in en_keys
    words = extract_numeric_claims("within two years and after five hours; две години и пет часа")
    word_keys = {claim.key for claim in words}
    assert (2.0, "year") in word_keys
    assert (5.0, "hour") in word_keys


def test_cross_lingual_numeric_claims_match_parent_provisions() -> None:
    analysis, hits = _consumer_hits(
        "Купих си слушалки онлайн и искам да ги върна след 10 дни.",
        "bg",
    )
    answer = generate_extractive_answer(analysis, hits)
    result = verify_answer(answer, hits, analysis)
    assert result.abstained is False
    assert result.numeric_claims_checked >= 1
    assert result.numeric_mismatches_dropped == 0

    withdrawal = next(hit for hit in hits if hit.chunk.article == "9")
    citation = _citation_from_hit(withdrawal, "en")
    grounded = verify_answer(
        answer.model_copy(
            update={
                "rights": [
                    RightsStatement(
                        text="Можете да се откажете в срок от 14 days след получаване.",
                        citations=[citation],
                    )
                ],
                "obligations_and_deadlines": answer.obligations_and_deadlines,
            }
        ),
        hits,
        analysis,
    )
    assert grounded.abstained is False
    assert grounded.numeric_mismatches_found == 0


def test_hallucinated_days_euros_and_kilometres_are_dropped() -> None:
    analysis, hits = _consumer_hits(
        "I bought headphones online and want to return them after 10 days.",
        "en",
    )
    answer = generate_extractive_answer(analysis, hits)
    citation = answer.citations[0]
    poisoned = answer.model_copy(
        update={
            "rights": [
                *answer.rights,
                RightsStatement(
                    text="You always have 30 days to return any purchase.",
                    citations=[citation],
                ),
            ],
            "obligations_and_deadlines": [
                *answer.obligations_and_deadlines,
                ObligationDeadline(
                    text="The trader must refund 500 EUR immediately.",
                    deadline="30 days",
                    citations=[citation],
                ),
            ],
        }
    )
    result = verify_answer(poisoned, hits, analysis)
    assert result.numeric_mismatches_found >= 2
    assert result.numeric_mismatches_dropped >= 2
    remaining = " ".join(
        [item.text for item in result.answer.rights]
        + [item.text for item in result.answer.obligations_and_deadlines]
        + [item.deadline or "" for item in result.answer.obligations_and_deadlines]
    )
    assert "30 days" not in remaining
    assert "500 EUR" not in remaining
    assert result.abstained is False

    air_analysis, air_hits = _air_hits(
        "My flight from Sofia was cancelled. Am I entitled to compensation?",
        "en",
    )
    air_answer = generate_extractive_answer(air_analysis, air_hits)
    air_citation = air_answer.citations[0]
    km_poison = air_answer.model_copy(
        update={
            "rights": [
                RightsStatement(
                    text="Compensation is EUR 250 for flights over 9000 km.",
                    citations=[air_citation],
                )
            ],
            "obligations_and_deadlines": air_answer.obligations_and_deadlines,
        }
    )
    km_result = verify_answer(km_poison, air_hits, air_analysis)
    assert km_result.numeric_mismatches_found >= 1
    assert all("9000" not in item.text for item in km_result.answer.rights)


def test_bulgarian_hallucinated_deadline_and_amount_are_dropped() -> None:
    analysis, hits = _air_hits(
        "Отмениха ми полета от София. Имам ли право на обезщетение?",
        "bg",
    )
    answer = generate_extractive_answer(analysis, hits)
    citation = answer.citations[0]
    poisoned = answer.model_copy(
        update={
            "rights": [
                RightsStatement(
                    text="Пътникът има право на 500 евро обезщетение за полети над 9000 км.",
                    citations=[citation],
                )
            ],
            "obligations_and_deadlines": [
                ObligationDeadline(
                    text="Подайте искането в срок от 30 дни.",
                    deadline="30 дни",
                    citations=[citation],
                )
            ],
        }
    )
    result = verify_answer(poisoned, hits, analysis)
    assert result.numeric_mismatches_dropped >= 1
    if result.abstained:
        assert result.abstention_reason == "unsupported_numeric_claims"
        assert result.answer.rights == []
    else:
        blob = " ".join(item.text for item in result.answer.rights)
        assert "500 евро" not in blob
        assert "9000" not in blob


def test_all_numeric_hallucinations_trigger_abstention() -> None:
    analysis, hits = _consumer_hits(
        "I bought headphones online and want to return them after 10 days.",
        "en",
    )
    answer = generate_extractive_answer(analysis, hits)
    citation = answer.citations[0]
    poisoned = answer.model_copy(
        update={
            "rights": [
                RightsStatement(
                    text="You have 30 days to withdraw from any shop purchase.",
                    citations=[citation],
                )
            ],
            "obligations_and_deadlines": [
                ObligationDeadline(
                    text="Return the goods within 45 days.",
                    deadline="45 days",
                    citations=[citation],
                )
            ],
        }
    )
    result = verify_answer(poisoned, hits, analysis)
    assert result.abstained is True
    assert result.abstention_reason == "unsupported_numeric_claims"
    assert result.answer.rights == []
    assert result.answer.obligations_and_deadlines == []
    assert result.numeric_claims_checked >= 2
    assert result.numeric_mismatches_dropped >= 2


def test_ask_trace_exposes_numeric_verification_counts() -> None:
    set_retriever(None)
    response = ask(
        AskRequest(
            question="I bought headphones online and want to return them after 10 days.",
            force_extractive=True,
        )
    )
    assert response.answer.abstained is False
    assert response.trace.numeric_claims_checked >= 1
    assert response.trace.numeric_mismatches_dropped == 0
