"""Build and persist an in-memory retrieval index from parsed legal documents."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from rights_rag.ingestion.models import ParsedDocument, ParsedProvision
from rights_rag.retrieval.chunker import chunk_documents
from rights_rag.retrieval.embeddings import EmbeddingProvider, get_embedding_provider
from rights_rag.retrieval.hybrid import HybridRetriever
from rights_rag.retrieval.models import RetrievalChunk
from rights_rag.retrieval.reranker import RerankerProvider, get_reranker_provider


def load_parsed_jsonl(path: Path) -> list[ParsedDocument]:
    """Reassemble ParsedDocument objects from the Phase 1 JSONL export."""

    documents: dict[tuple[str, str, str], ParsedDocument] = {}
    provisions: dict[tuple[str, str, str], list[ParsedProvision]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (
                record["document_slug"],
                record["version_label"],
                record["language"],
            )
            if record.get("record_type") == "document":
                payload = {
                    field: record[field] for field in ParsedDocument.model_fields if field in record
                }
                payload["provisions"] = []
                documents[key] = ParsedDocument.model_validate(payload)
                provisions.setdefault(key, [])
            elif record.get("record_type") == "provision":
                provisions.setdefault(key, []).append(ParsedProvision.model_validate(record))
    assembled: list[ParsedDocument] = []
    for key, document in documents.items():
        assembled.append(document.model_copy(update={"provisions": provisions.get(key, [])}))
    return assembled


def build_retriever(
    documents: Iterable[ParsedDocument],
    *,
    embedder: EmbeddingProvider | None = None,
    reranker: RerankerProvider | None = None,
    embedding_provider: str = "hash",
    reranker_provider: str = "lexical",
    allow_real_models: bool = False,
) -> HybridRetriever:
    chunks = chunk_documents(documents)
    return retriever_from_chunks(
        chunks,
        embedder=embedder,
        reranker=reranker,
        embedding_provider=embedding_provider,
        reranker_provider=reranker_provider,
        allow_real_models=allow_real_models,
    )


def retriever_from_chunks(
    chunks: Sequence[RetrievalChunk],
    *,
    embedder: EmbeddingProvider | None = None,
    reranker: RerankerProvider | None = None,
    embedding_provider: str = "hash",
    reranker_provider: str = "lexical",
    allow_real_models: bool = False,
) -> HybridRetriever:
    embedder = embedder or get_embedding_provider(
        embedding_provider, allow_real_model=allow_real_models
    )
    reranker = reranker or get_reranker_provider(
        reranker_provider, allow_real_model=allow_real_models
    )
    return HybridRetriever(chunks, embedder=embedder, reranker=reranker)


def save_index(chunks: Sequence[RetrievalChunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.model_dump(mode="json") for chunk in chunks]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index(path: Path) -> list[RetrievalChunk]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [RetrievalChunk.model_validate(item) for item in payload]


def index_jsonl(
    jsonl_path: Path,
    *,
    output_path: Path | None = None,
) -> list[RetrievalChunk]:
    documents = load_parsed_jsonl(jsonl_path)
    chunks = chunk_documents(documents)
    if output_path is not None:
        save_index(chunks, output_path)
    return chunks
