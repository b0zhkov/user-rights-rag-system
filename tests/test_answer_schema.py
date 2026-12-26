"""Unit tests for the structured answer contract."""

import pytest
from pydantic import ValidationError

from rights_rag.constants import (
    ABSTENTION_EN,
    AI_TRANSPARENCY_BG,
    AI_TRANSPARENCY_EN,
    DISCLAIMER_BG,
    DISCLAIMER_EN,
)
from rights_rag.schemas.answer import Citation, StructuredAnswer, default_disclaimer


def test_grounded_answer_accepts_rights_obligations_and_citations(
    grounded_answer: StructuredAnswer,
) -> None:
    dumped = grounded_answer.model_dump()
    assert dumped["insufficient_basis"] is False
    assert dumped["rights"][0]["citations"][0]["article"] == "5"
    assert dumped["obligations_and_deadlines"][0]["deadline"]
    assert dumped["disclaimer"] == DISCLAIMER_EN
    assert dumped["citations"][0]["version"] == "02004R0261-20050217"


def test_citation_requires_act_article_and_version() -> None:
    with pytest.raises(ValidationError):
        Citation(act="GDPR", article="17", version="", language="en")
    with pytest.raises(ValidationError):
        Citation(act=" ", article="17", version="02016R0679-20160504", language="en")


def test_abstention_answer_cannot_assert_rights(sample_citation: Citation) -> None:
    with pytest.raises(ValidationError):
        StructuredAnswer(
            language="en",
            domain="consumer",
            short_answer=ABSTENTION_EN,
            rights=[{"text": "You can always return goods.", "citations": [sample_citation]}],
            insufficient_basis=True,
            disclaimer=DISCLAIMER_EN,
            ai_transparency_notice=AI_TRANSPARENCY_EN,
        )


def test_valid_abstention_answer() -> None:
    answer = StructuredAnswer(
        language="en",
        domain="out_of_scope",
        short_answer=ABSTENTION_EN,
        next_steps=["Contact the competent authority for this area."],
        not_covered=["This question is outside the four MVP domains."],
        insufficient_basis=True,
        disclaimer=DISCLAIMER_EN,
        ai_transparency_notice=AI_TRANSPARENCY_EN,
    )
    assert answer.rights == []
    assert answer.citations == []


def test_grounded_answer_requires_citations(sample_citation: Citation) -> None:
    with pytest.raises(ValidationError):
        StructuredAnswer(
            language="en",
            domain="labour",
            short_answer="You have paid annual leave.",
            rights=[
                {"text": "Paid annual leave is a statutory right.", "citations": [sample_citation]}
            ],
            insufficient_basis=False,
            disclaimer=DISCLAIMER_EN,
            ai_transparency_notice=AI_TRANSPARENCY_EN,
        )


def test_disclaimer_must_match_language() -> None:
    with pytest.raises(ValidationError):
        StructuredAnswer(
            language="bg",
            domain="out_of_scope",
            short_answer="Няма достатъчно основание.",
            insufficient_basis=True,
            disclaimer=DISCLAIMER_EN,
            ai_transparency_notice=AI_TRANSPARENCY_BG,
        )


def test_default_disclaimer_helper() -> None:
    assert default_disclaimer("bg") == DISCLAIMER_BG
    assert default_disclaimer("en") == DISCLAIMER_EN
