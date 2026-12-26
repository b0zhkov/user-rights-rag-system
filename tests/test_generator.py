"""Grounded generator tests for extractive mode and LLM JSON coercion."""

from rights_rag.constants import DISCLAIMER_BG, DISCLAIMER_EN
from rights_rag.qa.generator import generate_answer, generate_extractive_answer, parse_llm_answer
from rights_rag.qa.query_pipeline import analyze_query
from rights_rag.retrieval.models import SearchQuery
from rights_rag.retrieval.service import get_retriever, set_retriever


def _hits(question: str, domain: str, language: str):
    set_retriever(None)
    analysis = analyze_query(question, language=language, domain=domain)  # type: ignore[arg-type]
    retriever = get_retriever()
    hits = retriever.search(
        SearchQuery(
            text=analysis.rewritten_query,
            language=language,  # type: ignore[arg-type]
            domain=domain,  # type: ignore[arg-type]
            top_k=8,
            mode="hybrid_rrf",
        )
    )
    return analysis, hits


def test_extractive_answer_returns_rights_citations_and_disclaimer() -> None:
    analysis, hits = _hits("Искам да ми изтрият личните данни.", "personal_data", "bg")
    answer = generate_extractive_answer(analysis, hits)
    assert answer.abstained is False
    assert answer.rights
    assert answer.citations
    assert answer.citations[0].quote
    assert answer.citations[0].article
    assert answer.disclaimer == DISCLAIMER_BG
    assert answer.suggested_followups
    assert 2 <= len(answer.suggested_followups) <= 3


def test_extractive_consumer_answer_includes_deadlines() -> None:
    analysis, hits = _hits(
        "Купих си слушалки онлайн и искам да ги върна след 10 дни.",
        "consumer",
        "bg",
    )
    answer = generate_extractive_answer(analysis, hits)
    assert answer.obligations_and_deadlines
    assert any(item.deadline for item in answer.obligations_and_deadlines)
    assert answer.disclaimer == DISCLAIMER_BG


def test_extractive_english_disclaimer() -> None:
    analysis, hits = _hits("I want my personal data deleted.", "personal_data", "en")
    answer, mode = generate_answer(analysis, hits, force_extractive=True)
    assert mode == "extractive"
    assert answer.disclaimer == DISCLAIMER_EN
    assert answer.language == "en"


def test_out_of_scope_generation_abstains() -> None:
    analysis = analyze_query("Как да си сменя името?")
    answer, _mode = generate_answer(analysis, [], force_extractive=True)
    assert answer.abstained is True
    assert answer.domain == "out_of_scope"
    assert answer.rights == []


class _FakeLLM:
    def complete_json(self, *, system: str, user: str) -> dict:
        assert "Provisions:" in user
        return {
            "short_answer": "You can ask for erasure of personal data.",
            "rights": [
                {
                    "text": "The data subject has the right to erasure.",
                    "citations": [
                        {
                            "act": "Regulation (EU) 2016/679 (General Data Protection Regulation)",
                            "article": "17",
                            "paragraph": "1",
                            "version": "02016R0679-20160504",
                            "language": "en",
                            "document_slug": "eu-reg-gdpr",
                            "quote": "The data subject shall have the right to obtain",
                        }
                    ],
                }
            ],
            "obligations_and_deadlines": [],
            "citations": [
                {
                    "act": "Regulation (EU) 2016/679 (General Data Protection Regulation)",
                    "article": "17",
                    "paragraph": "1",
                    "version": "02016R0679-20160504",
                    "language": "en",
                    "document_slug": "eu-reg-gdpr",
                    "quote": "The data subject shall have the right to obtain",
                }
            ],
            "suggested_followups": ["Can I withdraw consent?", "How do I get a copy of my data?"],
        }


def test_llm_payload_is_coerced_into_structured_answer() -> None:
    analysis, hits = _hits("I want my personal data deleted.", "personal_data", "en")
    payload = _FakeLLM().complete_json(system="", user="Provisions:\n...")
    answer = parse_llm_answer(payload, analysis, hits)
    assert answer.rights
    assert answer.citations[0].article == "17"
    generated, mode = generate_answer(analysis, hits, provider=_FakeLLM())
    assert mode == "llm"
    assert generated.disclaimer == DISCLAIMER_EN
