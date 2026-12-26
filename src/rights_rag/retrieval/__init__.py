"""Phase 2 retrieval: structure-aware chunks, hybrid search, and reranking."""

from rights_rag.retrieval.chunker import chunk_document, chunk_documents
from rights_rag.retrieval.models import RetrievalChunk, SearchHit, SearchQuery

__all__ = [
    "RetrievalChunk",
    "SearchHit",
    "SearchQuery",
    "chunk_document",
    "chunk_documents",
]
