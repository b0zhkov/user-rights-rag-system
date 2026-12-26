"""HTTP routes for the rights-rag API."""

from fastapi import APIRouter, HTTPException, Query

from rights_rag import __version__
from rights_rag.observability.traces import get_trace_store, record_ask_trace
from rights_rag.qa.service import ask as run_ask
from rights_rag.retrieval.service import search as run_search
from rights_rag.schemas.ask import AskRequest, AskResponse
from rights_rag.schemas.health import HealthResponse
from rights_rag.schemas.search import SearchRequest, SearchResponse
from rights_rag.schemas.sources import SourcesResponse
from rights_rag.schemas.traces import TracesResponse
from rights_rag.sources.loader import SourceRegistryError, load_source_registry

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(version=__version__)


@router.get("/sources", response_model=SourcesResponse)
def list_sources() -> SourcesResponse:
    try:
        registry = load_source_registry()
    except SourceRegistryError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return SourcesResponse(
        verified_at=registry.verified_at,
        domains=registry.domains,
        documents=registry.documents,
        sources=registry.sources,
        cellar=registry.cellar,
    )


@router.post("/search", response_model=SearchResponse)
def search_provisions(request: SearchRequest) -> SearchResponse:
    try:
        return run_search(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest) -> AskResponse:
    try:
        response = run_ask(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    record_ask_trace(response)
    return response


@router.get("/traces", response_model=TracesResponse)
def list_traces(
    limit: int = Query(default=50, ge=1, le=50),
) -> TracesResponse:
    return get_trace_store().snapshot(limit=limit)
