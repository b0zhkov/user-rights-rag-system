"""Citation verification must reject fabricated citations and abstain when required."""

from rights_rag.qa.generator import generate_extractive_answer
from rights_rag.qa.query_pipeline import analyze_query
from rights_rag.qa.verifier import quote_overlaps, verify_answer, verify_citation
from rights_rag.retrieval.models import SearchQuery
from rights_rag.retrieval.service import get_retriever, set_retriever
from rights_rag.schemas.answer import Citation, RightsStatement


def _gdpr_hits():
    set_retriever(None)
    analysis = analyze_query("Искам да ми изтрият личните данни.")
    hits = get_retriever().search(
        SearchQuery(
            text=analysis.rewritten_query,
            language="bg",
            domain="personal_data",
            top_k=8,
            mode="hybrid_rrf",
        )
    )
    return analysis, hits


def test_quote_overlap_accepts_verbatim_snippet() -> None:
    source = "Субектът на данни има право да поиска изтриване на личните данни."
    assert quote_overlaps("право да поиска изтриване", source)
    assert not quote_overlaps("измислен член за данъчна декларация", source)


def test_verified_extractive_citations_match_retrieved_parents() -> None:
    analysis, hits = _gdpr_hits()
    answer = generate_extractive_answer(analysis, hits)
    result = verify_answer(answer, hits, analysis)
    assert result.abstained is False
    assert result.verified_citation_count >= 1
    assert result.fabricated_removed == 0
    for citation in result.answer.citations:
        assert verify_citation(citation, hits).verified


def test_hallucinated_citation_is_rejected() -> None:
    analysis, hits = _gdpr_hits()
    fake = Citation(
        act="GDPR",
        article="99",
        paragraph="1",
        version="02016R0679-20160504",
        language="bg",
        quote="Субектът има 30 дни да изтрие данъчната декларация.",
        document_slug="eu-reg-gdpr",
    )
    check = verify_citation(fake, hits)
    assert check.verified is False

    answer = generate_extractive_answer(analysis, hits)
    poisoned = answer.model_copy(
        update={
            "citations": [*answer.citations, fake],
            "rights": [
                *answer.rights,
                RightsStatement(text="Имате право по измисления член 99.", citations=[fake]),
            ],
        }
    )
    result = verify_answer(poisoned, hits, analysis)
    assert result.fabricated_removed >= 1
    assert all(citation.article != "99" for citation in result.answer.citations)
    assert all(
        citation.article != "99" for item in result.answer.rights for citation in item.citations
    )


def test_wrong_quote_on_real_article_is_rejected() -> None:
    _analysis, hits = _gdpr_hits()
    real = next(hit for hit in hits if hit.chunk.article == "17")
    mismatched = Citation(
        act=real.chunk.act_title,
        article="17",
        paragraph=real.chunk.paragraph,
        version=real.chunk.version_label,
        language="bg",
        quote="Работодателят дължи обезщетение за неизползван отпуск.",
        document_slug=real.chunk.document_slug,
        celex=real.chunk.celex,
    )
    assert verify_citation(mismatched, hits).verified is False


def test_abstains_when_no_verified_citations_remain() -> None:
    analysis, hits = _gdpr_hits()
    fake = Citation(
        act="Invented Act",
        article="1",
        version="none",
        language="bg",
        quote="not in corpus",
    )
    answer = generate_extractive_answer(analysis, hits)
    stripped = answer.model_copy(
        update={
            "citations": [fake],
            "rights": [RightsStatement(text="Invented right.", citations=[fake])],
            "obligations_and_deadlines": [],
        }
    )
    result = verify_answer(stripped, hits, analysis)
    assert result.abstained is True
    assert result.abstention_reason == "no_verified_citations"
    assert result.answer.rights == []


def test_abstains_on_out_of_scope_and_empty_retrieval() -> None:
    analysis, hits = _gdpr_hits()
    answer = generate_extractive_answer(analysis, hits)
    oos = analyze_query("What does US law say about tax refunds?")
    oos_result = verify_answer(answer, hits, oos)
    assert oos_result.abstained is True
    assert oos_result.abstention_reason == "out_of_scope"

    empty = verify_answer(answer, [], analysis)
    assert empty.abstained is True
    assert empty.abstention_reason == "retrieval_below_threshold"
