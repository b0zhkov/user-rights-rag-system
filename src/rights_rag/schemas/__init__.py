"""Pydantic schemas for API requests and responses."""

from rights_rag.legal.cross_references import NationalReference
from rights_rag.schemas.answer import (
    Citation,
    ObligationDeadline,
    RightsStatement,
    StructuredAnswer,
)
from rights_rag.schemas.ask import (
    AskRequest,
    AskResponse,
    AskTrace,
    ClarifyingPrompt,
    ConversationTurn,
)
from rights_rag.schemas.health import HealthResponse
from rights_rag.schemas.search import SearchHitResponse, SearchRequest, SearchResponse
from rights_rag.schemas.sources import SourcesResponse
from rights_rag.schemas.traces import TraceRecord, TracesResponse

__all__ = [
    "AskRequest",
    "AskResponse",
    "AskTrace",
    "Citation",
    "ClarifyingPrompt",
    "ConversationTurn",
    "HealthResponse",
    "NationalReference",
    "ObligationDeadline",
    "RightsStatement",
    "SearchHitResponse",
    "SearchRequest",
    "SearchResponse",
    "SourcesResponse",
    "StructuredAnswer",
    "TraceRecord",
    "TracesResponse",
]
