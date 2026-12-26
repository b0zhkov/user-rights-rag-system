"""HTTP routes for the Phase 0 foundation API."""

from fastapi import APIRouter, HTTPException

from rights_rag import __version__
from rights_rag.schemas.health import HealthResponse
from rights_rag.schemas.sources import SourcesResponse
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
