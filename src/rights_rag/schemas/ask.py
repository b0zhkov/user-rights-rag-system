"""Ask request, structured answer envelope, and lightweight step trace."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from rights_rag.constants import DomainId, LanguageCode
from rights_rag.retrieval.models import RetrievalMode
from rights_rag.schemas.answer import StructuredAnswer

MAX_CONVERSATION_TURNS = 6
MAX_CONVERSATION_TURN_CHARS = 800


class ConversationTurn(BaseModel):
    """One bounded prior turn. History text is never stored in GET /traces."""

    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=MAX_CONVERSATION_TURN_CHARS)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    language: LanguageCode | None = None
    domain: DomainId | None = None
    clarifications: dict[str, str] = Field(default_factory=dict)
    conversation_history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=MAX_CONVERSATION_TURNS,
        description=(
            "Optional prior turns, at most the last 3 user-assistant pairs. "
            "Used only to contextualize a follow-up; never logged verbatim."
        ),
    )
    as_of: date | None = None
    mode: RetrievalMode = "hybrid_rrf"
    top_k: int = Field(default=8, ge=1, le=20)
    force_extractive: bool = False


class ClarifyingPrompt(BaseModel):
    id: str
    question: str
    options: list[str] = Field(default_factory=list)


class AskTrace(BaseModel):
    language: LanguageCode
    domain: str
    original_query: str = ""
    rewritten_query: str
    retrieval_mode: RetrievalMode
    generator_mode: str
    retrieved_citation_count: int
    verified_citation_count: int
    fabricated_removed: int = 0
    numeric_claims_checked: int = 0
    numeric_mismatches_found: int = 0
    numeric_mismatches_dropped: int = 0
    history_turns_used: int = 0
    national_reference_count: int = 0
    contextualized_query: str = ""
    latency_ms: dict[str, float] = Field(default_factory=dict)
    clarifying_question_ids: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    question: str
    answer: StructuredAnswer
    trace: AskTrace
    clarifying: list[ClarifyingPrompt] = Field(
        default_factory=list,
        description="Structured clarifying questions with clickable options for the demo UI.",
    )
