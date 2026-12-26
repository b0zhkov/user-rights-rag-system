"""Structured answer contract: rights, obligations, deadlines, and citations."""

from datetime import date
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator

from rights_rag.constants import (
    AI_TRANSPARENCY_BG,
    AI_TRANSPARENCY_EN,
    DISCLAIMER_BG,
    DISCLAIMER_EN,
    DomainId,
    LanguageCode,
)
from rights_rag.legal.cross_references import NationalReference


class Citation(BaseModel):
    """A verified pointer to an official provision."""

    act: str = Field(min_length=1, description="Official act identifier or short title.")
    article: str = Field(min_length=1, description="Article number, e.g. '50' or '17'.")
    paragraph: str | None = Field(
        default=None,
        description=(
            "Paragraph or Bulgarian 'алинея' number, when the claim is narrower than the article."
        ),
    )
    point: str | None = Field(default=None, description="Point or letter, e.g. 'a' or '1'.")
    version: str = Field(
        min_length=1,
        description="Version label of the cited text, e.g. CELEX consolidated id or DV issue date.",
    )
    language: LanguageCode
    official_url: str | None = None
    celex: str | None = Field(
        default=None,
        description="CELEX identifier or Bulgarian law short title used as the act key.",
    )
    version_date: date | None = Field(
        default=None,
        description="Date of the cited consolidated or official text version.",
    )
    quote: str | None = Field(
        default=None,
        description="Optional verbatim excerpt from the official text.",
    )
    provision_id: str | None = Field(
        default=None,
        description="Internal provision identifier used during retrieval and citation checks.",
    )
    document_slug: str | None = Field(
        default=None,
        description="Internal document slug used to match retrieved parent provisions.",
    )

    @property
    def canonical_url(self) -> str | None:
        return self.official_url

    @field_validator("act", "article", "version")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped


class RightsStatement(BaseModel):
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class ObligationDeadline(BaseModel):
    text: str = Field(min_length=1)
    deadline: str | None = Field(
        default=None,
        description="Human-readable deadline rule, e.g. '14 days from delivery'.",
    )
    consequence_if_missed: str | None = None
    citations: list[Citation] = Field(min_length=1)


class StructuredAnswer(BaseModel):
    """Grounded bilingual answer returned to the user."""

    language: LanguageCode
    domain: DomainId | Literal["out_of_scope"]
    short_answer: str = Field(min_length=1)
    rights: list[RightsStatement] = Field(default_factory=list)
    obligations_and_deadlines: list[ObligationDeadline] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(
        default_factory=list,
        description="Deduplicated verified citations used in the answer.",
    )
    national_references: list[NationalReference] = Field(
        default_factory=list,
        description=(
            "Verified Bulgarian transposition or enforcement references for the cited provisions."
        ),
    )
    not_covered: list[str] = Field(default_factory=list)
    insufficient_basis: bool = Field(
        description=(
            "Abstention flag. True when retrieval or citation checks cannot support an answer."
        ),
    )
    abstained: bool = Field(
        default=False,
        description="Alias of insufficient_basis used by the Phase 3 /ask contract.",
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Machine-readable reason when the system abstains.",
    )
    follow_up_questions: list[str] = Field(default_factory=list)
    suggested_followups: list[str] = Field(
        default_factory=list,
        description="Two or three helpful next questions in the user's language.",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="One or two concise questions when a critical fact is missing.",
    )
    disclaimer: str = Field(min_length=1)
    ai_transparency_notice: str = Field(min_length=1)
    text_versions: list[str] = Field(
        default_factory=list,
        description="Version labels of the legal texts the answer relies on.",
    )

    @model_validator(mode="before")
    @classmethod
    def _sync_phase3_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        if "abstained" not in payload and "insufficient_basis" in payload:
            payload["abstained"] = payload["insufficient_basis"]
        elif "insufficient_basis" not in payload and "abstained" in payload:
            payload["insufficient_basis"] = payload["abstained"]
        if not payload.get("suggested_followups") and payload.get("follow_up_questions"):
            payload["suggested_followups"] = list(payload["follow_up_questions"])
        elif not payload.get("follow_up_questions") and payload.get("suggested_followups"):
            payload["follow_up_questions"] = list(payload["suggested_followups"])
        return payload

    @model_validator(mode="after")
    def _validate_grounding_and_disclaimer(self) -> Self:
        expected_disclaimer = DISCLAIMER_BG if self.language == "bg" else DISCLAIMER_EN
        expected_notice = AI_TRANSPARENCY_BG if self.language == "bg" else AI_TRANSPARENCY_EN
        if self.disclaimer != expected_disclaimer:
            raise ValueError(
                "disclaimer must match the official informational notice for the answer language"
            )
        if self.ai_transparency_notice != expected_notice:
            raise ValueError("ai_transparency_notice must match the AI Act Article 50 notice")
        if self.abstained != self.insufficient_basis:
            raise ValueError("abstained must match insufficient_basis")
        if self.suggested_followups and self.follow_up_questions:
            if self.suggested_followups != self.follow_up_questions:
                raise ValueError("suggested_followups must match follow_up_questions")
        elif self.suggested_followups and not self.follow_up_questions:
            self.follow_up_questions = list(self.suggested_followups)
        elif self.follow_up_questions and not self.suggested_followups:
            self.suggested_followups = list(self.follow_up_questions)

        grounded_items = [*self.rights, *self.obligations_and_deadlines]
        if self.insufficient_basis:
            if grounded_items:
                raise ValueError("abstention answers must not assert rights or obligations")
            if self.national_references:
                raise ValueError("abstention answers must not attach national references")
            return self
        if self.clarifying_questions and self.national_references:
            raise ValueError(
                "answers that ask a clarifying question must not attach national references"
            )

        if self.domain == "out_of_scope":
            raise ValueError("out-of-scope questions must set insufficient_basis=true")
        if not grounded_items:
            raise ValueError("a grounded answer must include at least one right or obligation")
        if not self.citations:
            raise ValueError("a grounded answer must include verified citations")
        return self


def default_disclaimer(language: LanguageCode) -> str:
    return DISCLAIMER_BG if language == "bg" else DISCLAIMER_EN


def default_ai_notice(language: LanguageCode) -> str:
    return AI_TRANSPARENCY_BG if language == "bg" else AI_TRANSPARENCY_EN
