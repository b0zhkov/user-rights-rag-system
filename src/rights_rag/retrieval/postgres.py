"""PostgreSQL persistence and FTS/pgvector search for retrieval chunks."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from rights_rag.db.models import Chunk, Document, DocumentVersion, Provision
from rights_rag.ingestion.models import ParsedDocument, ParsedProvision
from rights_rag.retrieval.chunker import chunk_document
from rights_rag.retrieval.embeddings import EmbeddingProvider
from rights_rag.retrieval.lexical import lexical_document, postgres_fts_query
from rights_rag.retrieval.models import RetrievalChunk, SearchQuery


def documents_from_session(session: Session) -> list[ParsedDocument]:
    """Rebuild parsed documents from the Phase 1 PostgreSQL tables."""

    documents = list(session.scalars(select(Document)))
    rebuilt: list[ParsedDocument] = []
    for document in documents:
        versions = list(
            session.scalars(
                select(DocumentVersion).where(DocumentVersion.document_id == document.id)
            )
        )
        for version in versions:
            provisions = list(
                session.scalars(
                    select(Provision)
                    .where(Provision.version_id == version.id)
                    .order_by(Provision.ordinal)
                )
            )
            id_to_key = {item.id: _provision_key(item, provisions) for item in provisions}
            parsed_provisions = [
                ParsedProvision(
                    key=id_to_key[item.id],
                    level=item.level,  # type: ignore[arg-type]
                    number=item.number,
                    label_display=item.label_display,
                    parent_key=id_to_key.get(item.parent_id) if item.parent_id else None,
                    heading=item.heading,
                    text=item.text,
                    amendment_notes=item.amendment_notes,
                    subdivision_kind=item.subdivision_kind,  # type: ignore[arg-type]
                    ordinal=item.ordinal,
                    language=item.language,  # type: ignore[arg-type]
                )
                for item in provisions
            ]
            rebuilt.append(
                ParsedDocument(
                    document_slug=document.slug,
                    jurisdiction=document.jurisdiction,  # type: ignore[arg-type]
                    document_type=document.document_type,  # type: ignore[arg-type]
                    celex=document.celex,
                    title_bg=document.title_bg,
                    title_en=document.title_en,
                    domains=list(document.domains),
                    version_label=version.version_label,
                    language=version.language,  # type: ignore[arg-type]
                    valid_from=version.valid_from,
                    is_in_force=version.is_in_force,
                    applies_from_note=version.applies_from_note,
                    source_url=version.source_url,
                    retrieved_at=version.retrieved_at,
                    sha256=version.sha256,
                    content_format=version.content_format or "text",  # type: ignore[arg-type]
                    storage_path=version.storage_path,
                    provisions=parsed_provisions,
                )
            )
    return rebuilt


def index_session(
    session: Session,
    embedder: EmbeddingProvider,
    *,
    documents: Sequence[ParsedDocument] | None = None,
) -> int:
    """Chunk, embed, and upsert retrieval rows for every stored version."""

    parsed_documents = list(documents) if documents is not None else documents_from_session(session)
    written = 0
    for document in parsed_documents:
        version = session.scalar(
            select(DocumentVersion)
            .join(Document)
            .where(
                Document.slug == document.document_slug,
                DocumentVersion.version_label == document.version_label,
                DocumentVersion.language == document.language,
            )
        )
        if version is None:
            continue
        provisions = list(
            session.scalars(select(Provision).where(Provision.version_id == version.id))
        )
        key_to_id = {_provision_key(item, provisions): item.id for item in provisions}
        provision_ids = [item.id for item in provisions]
        if provision_ids:
            session.execute(delete(Chunk).where(Chunk.provision_id.in_(provision_ids)))
        chunks = chunk_document(document)
        vectors = embedder.embed([chunk.text_for_embedding for chunk in chunks]) if chunks else []
        for chunk, vector in zip(chunks, vectors, strict=True):
            provision_id = key_to_id.get(chunk.provision_key) or key_to_id.get(
                chunk.parent_article_key
            )
            if provision_id is None:
                continue
            parent_id = key_to_id.get(chunk.parent_article_key)
            stemmed = lexical_document(chunk.text_for_lexical, chunk.language)
            row = Chunk(
                provision_id=provision_id,
                parent_article_id=parent_id,
                language=chunk.language,
                text_for_embedding=chunk.text_for_embedding,
                text_for_lexical=stemmed,
                embedding=vector,
                embedding_model=embedder.model_name,
                fts_metadata=chunk.metadata(),
            )
            session.add(row)
            session.flush()
            session.execute(
                text(
                    "UPDATE chunks SET fts_vector = to_tsvector('simple', :stemmed) "
                    "WHERE id = :chunk_id"
                ),
                {"stemmed": stemmed, "chunk_id": row.id},
            )
            written += 1
    session.flush()
    return written


def search_fts(session: Session, query: SearchQuery, *, top_k: int = 40) -> list[tuple[str, float]]:
    language = query.language or "bg"
    tsquery = postgres_fts_query(query.text, language)
    if not tsquery:
        return []
    sql = """
        SELECT chunks.id::text AS chunk_id,
               ts_rank_cd(chunks.fts_vector, to_tsquery('simple', :tsquery)) AS score
        FROM chunks
        JOIN provisions ON provisions.id = chunks.provision_id
        JOIN document_versions ON document_versions.id = provisions.version_id
        JOIN documents ON documents.id = document_versions.document_id
        WHERE chunks.fts_vector @@ to_tsquery('simple', :tsquery)
    """
    params: dict[str, object] = {"tsquery": tsquery, "limit": top_k}
    if query.in_force_only:
        sql += " AND document_versions.is_in_force IS TRUE"
    if query.language:
        sql += " AND (chunks.language = :language OR documents.jurisdiction = 'BG')"
        params["language"] = query.language
    if query.domain:
        sql += " AND :domain = ANY(documents.domains)"
        params["domain"] = query.domain
    if query.as_of:
        sql += (
            " AND (document_versions.valid_from IS NULL OR document_versions.valid_from <= :as_of)"
            " AND (document_versions.valid_to IS NULL OR document_versions.valid_to > :as_of)"
        )
        params["as_of"] = query.as_of
    sql += " ORDER BY score DESC LIMIT :limit"
    rows = session.execute(text(sql), params)
    return [(row.chunk_id, float(row.score)) for row in rows]


def search_dense(
    session: Session,
    query_vector: Sequence[float],
    query: SearchQuery,
    *,
    top_k: int = 40,
) -> list[tuple[str, float]]:
    sql = """
        SELECT chunks.id::text AS chunk_id,
               1 - (chunks.embedding <=> CAST(:embedding AS vector)) AS score
        FROM chunks
        JOIN provisions ON provisions.id = chunks.provision_id
        JOIN document_versions ON document_versions.id = provisions.version_id
        JOIN documents ON documents.id = document_versions.document_id
        WHERE chunks.embedding IS NOT NULL
    """
    params: dict[str, object] = {
        "embedding": _vector_literal(query_vector),
        "limit": top_k,
    }
    if query.in_force_only:
        sql += " AND document_versions.is_in_force IS TRUE"
    if query.language:
        sql += " AND (chunks.language = :language OR documents.jurisdiction = 'BG')"
        params["language"] = query.language
    if query.domain:
        sql += " AND :domain = ANY(documents.domains)"
        params["domain"] = query.domain
    if query.as_of:
        sql += (
            " AND (document_versions.valid_from IS NULL OR document_versions.valid_from <= :as_of)"
            " AND (document_versions.valid_to IS NULL OR document_versions.valid_to > :as_of)"
        )
        params["as_of"] = query.as_of
    sql += " ORDER BY chunks.embedding <=> CAST(:embedding AS vector) LIMIT :limit"
    rows = session.execute(text(sql), params)
    return [(row.chunk_id, float(row.score)) for row in rows]


def chunks_from_session(session: Session) -> list[RetrievalChunk]:
    return [
        chunk for document in documents_from_session(session) for chunk in chunk_document(document)
    ]


def _provision_key(provision: Provision, provisions: Sequence[Provision]) -> str:
    by_id = {item.id: item for item in provisions}
    parts: list[str] = []
    current: Provision | None = provision
    chain: list[Provision] = []
    seen: set[object] = set()
    while current is not None and current.id not in seen:
        seen.add(current.id)
        chain.append(current)
        current = by_id.get(current.parent_id) if current.parent_id else None
    article_started = False
    for item in reversed(chain):
        if item.level == "chapter" and item.number and not article_started:
            parts.append(f"ch.{item.number}")
        elif item.level == "section" and item.number and not article_started:
            parts.append(f"sec.{item.number}")
        elif item.level == "article" and item.number:
            article_started = True
            parts = [f"art.{item.number}"]
        elif item.level == "paragraph" and item.number:
            parts.append(f"para.{item.number}")
        elif item.level == "point" and item.number:
            parts.append(f"pt.{item.number}")
        elif item.level == "letter" and item.number:
            parts.append(f"let.{item.number}")
    return "/".join(parts) or provision.label_display


def _vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"


def version_active_on(valid_from: date | None, valid_to: date | None, as_of: date) -> bool:
    if valid_from is not None and valid_from > as_of:
        return False
    return not (valid_to is not None and valid_to <= as_of)
