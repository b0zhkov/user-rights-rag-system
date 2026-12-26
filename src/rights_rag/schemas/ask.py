"""Ask request, structured answer envelope, and lightweight step trace."""

from datetime import date

from pydantic import BaseModel, Field

from rights_rag.constants import DomainId, LanguageCode
from rights_rag.retrieval.models import RetrievalMode
from rights_rag.schemas.answer import StructuredAnswer


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    language: LanguageCode | None = None
    domain: DomainId | None = None
    clarifications: dict[str, str] = Field(default_factory=dict)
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
