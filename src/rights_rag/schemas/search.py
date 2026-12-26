"""Search request and response contracts for hybrid retrieval."""

from datetime import date

from pydantic import BaseModel, Field

from rights_rag.constants import DomainId, Jurisdiction, LanguageCode
from rights_rag.retrieval.models import RetrievalMode


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    language: LanguageCode | None = None
    domain: DomainId | None = None
    jurisdiction: Jurisdiction | None = None
    as_of: date | None = None
    in_force_only: bool = True
    top_k: int = Field(default=10, ge=1, le=50)
    mode: RetrievalMode = "hybrid_rrf"
    expand_parent: bool = True


class SearchHitResponse(BaseModel):
    rank: int
    score: float
    chunk_id: str
    document_slug: str
    act: str
    celex: str | None = None
    language: LanguageCode
    version: str
    version_date: date | None = None
    article: str
    paragraph: str | None = None
    point: str | None = None
    letter: str | None = None
    breadcrumb: str
    matched_text: str
    parent_article_key: str
    parent_text: str | None = None
    lexical_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    domains: list[str] = Field(default_factory=list)
    source_url: str | None = None


class SearchResponse(BaseModel):
    query: str
    language: LanguageCode
    mode: RetrievalMode
    hits: list[SearchHitResponse]
