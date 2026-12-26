"""Process-wide retrieval service used by FastAPI and the CLI."""

from __future__ import annotations

from pathlib import Path

from rights_rag.config import get_settings
from rights_rag.ingestion.bg_parser import parse_bg_text
from rights_rag.ingestion.eu_parser import parse_eu_payload
from rights_rag.retrieval.hybrid import HybridRetriever
from rights_rag.retrieval.index import (
    build_retriever,
    load_index,
    load_parsed_jsonl,
    retriever_from_chunks,
)
from rights_rag.retrieval.lexical import detect_language
from rights_rag.retrieval.models import SearchHit, SearchQuery
from rights_rag.schemas.search import SearchHitResponse, SearchRequest, SearchResponse

_RETRIEVER: HybridRetriever | None = None


def set_retriever(retriever: HybridRetriever | None) -> None:
    global _RETRIEVER
    _RETRIEVER = retriever


def get_retriever() -> HybridRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = load_default_retriever()
    return _RETRIEVER


def load_default_retriever() -> HybridRetriever:
    settings = get_settings()
    if settings.retrieval_index_path and settings.retrieval_index_path.is_file():
        chunks = load_index(settings.retrieval_index_path)
        return retriever_from_chunks(
            chunks,
            embedding_provider=settings.embedding_provider,
            reranker_provider=settings.reranker_provider,
            allow_real_models=settings.allow_real_models,
        )
    if settings.retrieval_jsonl_path and settings.retrieval_jsonl_path.is_file():
        documents = load_parsed_jsonl(settings.retrieval_jsonl_path)
        return build_retriever(
            documents,
            embedding_provider=settings.embedding_provider,
            reranker_provider=settings.reranker_provider,
            allow_real_models=settings.allow_real_models,
        )
    eval_corpus = _find_eval_corpus()
    if eval_corpus is not None:
        documents = load_parsed_jsonl(eval_corpus)
        return build_retriever(
            documents,
            embedding_provider=settings.embedding_provider,
            reranker_provider=settings.reranker_provider,
            allow_real_models=settings.allow_real_models,
        )
    documents = _demo_documents()
    return build_retriever(
        documents,
        embedding_provider=settings.embedding_provider,
        reranker_provider=settings.reranker_provider,
        allow_real_models=settings.allow_real_models,
    )


def search(request: SearchRequest) -> SearchResponse:
    retriever = get_retriever()
    language = request.language or detect_language(request.query)
    hits = retriever.search(
        SearchQuery(
            text=request.query,
            language=language,
            domain=request.domain,
            jurisdiction=request.jurisdiction,
            as_of=request.as_of,
            in_force_only=request.in_force_only,
            top_k=request.top_k,
            mode=request.mode,
            expand_parent=request.expand_parent,
        )
    )
    return SearchResponse(
        query=request.query,
        language=language,
        mode=request.mode,
        hits=[_hit_response(hit) for hit in hits],
    )


def _hit_response(hit: SearchHit) -> SearchHitResponse:
    chunk = hit.chunk
    return SearchHitResponse(
        rank=hit.rank,
        score=hit.score,
        chunk_id=chunk.chunk_id,
        document_slug=chunk.document_slug,
        act=chunk.act_title,
        celex=chunk.celex,
        language=chunk.language,
        version=chunk.version_label,
        version_date=chunk.version_date,
        article=chunk.article,
        paragraph=chunk.paragraph,
        point=chunk.point,
        letter=chunk.letter,
        breadcrumb=chunk.breadcrumb,
        matched_text=hit.matched_text,
        parent_article_key=chunk.parent_article_key,
        parent_text=hit.parent_text,
        lexical_rank=hit.lexical_rank,
        dense_rank=hit.dense_rank,
        rerank_score=hit.rerank_score,
        domains=list(chunk.domains),
        source_url=chunk.source_url,
    )


def _find_eval_corpus() -> Path | None:
    """Locate the bundled offline corpus from a checkout, Docker image, or cwd."""

    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "eval" / "corpus" / "mvp_retrieval_corpus.jsonl",
        Path.cwd() / "eval" / "corpus" / "mvp_retrieval_corpus.jsonl",
        Path("/app/eval/corpus/mvp_retrieval_corpus.jsonl"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _demo_documents():
    """Tiny offline corpus so /search works without Postgres or model weights."""

    from datetime import UTC, datetime

    root = Path(__file__).resolve().parents[3]
    fixtures = root / "tests" / "fixtures"
    documents = []
    gdpr = fixtures / "eu" / "gdpr_excerpt_bg.formex.xml"
    if gdpr.is_file():
        documents.append(
            parse_eu_payload(
                gdpr.read_bytes(),
                language="bg",
                document_slug="eu-reg-gdpr",
                document_type="regulation",
                celex="32016R0679",
                version_label="02016R0679-20160504",
                title_bg="Регламент (ЕС) 2016/679 (GDPR)",
                title_en="Regulation (EU) 2016/679 (GDPR)",
                domains=["personal_data"],
                source_url="http://publications.europa.eu/resource/celex/02016R0679-20160504",
                retrieved_at=datetime.now(UTC),
                is_in_force=True,
            )
        )
    gdpr_en = fixtures / "eu" / "gdpr_excerpt_en.xhtml"
    if gdpr_en.is_file():
        documents.append(
            parse_eu_payload(
                gdpr_en.read_bytes(),
                language="en",
                document_slug="eu-reg-gdpr",
                document_type="regulation",
                celex="02016R0679-20160504",
                version_label="02016R0679-20160504",
                title_bg="Регламент (ЕС) 2016/679 (GDPR)",
                title_en="Regulation (EU) 2016/679 (GDPR)",
                domains=["personal_data"],
                source_url="http://publications.europa.eu/resource/celex/02016R0679-20160504",
                retrieved_at=datetime.now(UTC),
                is_in_force=True,
            )
        )
    labour = fixtures / "bg" / "labour_code_excerpt.txt"
    if labour.is_file():
        documents.append(
            parse_bg_text(
                labour.read_text(encoding="utf-8"),
                document_slug="bg-labour-code",
                document_type="code",
                title_bg="Кодекс на труда",
                title_en="Labour Code",
                domains=["labour"],
                version_label="excerpt",
                source_url="https://iisda.government.bg/regulatory/704",
                retrieved_at=datetime.now(UTC),
            )
        )
    return documents
