"""Privacy-safe trace records exposed by GET /traces."""

from datetime import datetime

from pydantic import BaseModel, Field

from rights_rag.constants import LanguageCode
from rights_rag.retrieval.models import RetrievalMode


class TraceRecord(BaseModel):
    """Anonymized metadata for one /ask request. Never stores headers or raw PII."""

    id: str
    recorded_at: datetime
    question_preview: str = Field(
        description="Redacted and truncated question text. Full questions are not stored.",
    )
    rewritten_query_preview: str
    language: LanguageCode
    domain: str
    retrieval_mode: RetrievalMode
    generator_mode: str
    retrieved_citation_count: int
    verified_citation_count: int
    fabricated_removed: int = 0
    numeric_claims_checked: int = 0
    numeric_mismatches_dropped: int = 0
    history_turns_used: int = 0
    national_reference_count: int = 0
    abstained: bool = False
    clarifying_question_ids: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)


class TracesResponse(BaseModel):
    capacity: int
    count: int
    traces: list[TraceRecord]
