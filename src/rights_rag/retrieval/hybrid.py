"""Hybrid lexical + dense retrieval with RRF, filters, reranking, and parent expansion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import date

from rights_rag.retrieval.chunker import expand_to_parent_article
from rights_rag.retrieval.embeddings import EmbeddingProvider, dense_search
from rights_rag.retrieval.lexical import BM25Index, detect_language, lexical_tokens
from rights_rag.retrieval.models import RetrievalChunk, RetrievalMode, SearchHit, SearchQuery
from rights_rag.retrieval.reranker import RerankerProvider

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists with Reciprocal Rank Fusion."""

    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return fused


def chunk_matches_filters(chunk: RetrievalChunk, query: SearchQuery) -> bool:
    language = query.language or detect_language(query.text)
    if query.jurisdiction and chunk.jurisdiction != query.jurisdiction:
        return False
    if query.domain and query.domain not in chunk.domains:
        return False
    if query.in_force_only and not chunk.is_in_force:
        return False
    as_of = query.as_of
    if as_of is not None:
        if chunk.effective_from is not None and chunk.effective_from > as_of:
            return False
        if chunk.valid_to is not None and chunk.valid_to <= as_of:
            return False
    if chunk.language == language:
        return True
    # Bulgarian statutes have no official English text; allow cross-lingual hits.
    return language == "en" and chunk.jurisdiction == "BG" and chunk.language == "bg"


class HybridRetriever:
    """In-memory hybrid retriever used by the API, CLI, tests, and evaluation."""

    def __init__(
        self,
        chunks: Sequence[RetrievalChunk],
        *,
        embedder: EmbeddingProvider,
        reranker: RerankerProvider,
        bm25: BM25Index | None = None,
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.reranker = reranker
        self.by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.bm25 = bm25 or _build_bm25(self.chunks)
        if embeddings is None:
            self.embeddings = self.embedder.embed(
                [chunk.text_for_embedding for chunk in self.chunks]
            )
        else:
            self.embeddings = [list(vector) for vector in embeddings]
        self.chunk_ids = [chunk.chunk_id for chunk in self.chunks]

    def search(self, query: SearchQuery | str, **kwargs: object) -> list[SearchHit]:
        if isinstance(query, str):
            query = SearchQuery(text=query, **kwargs)  # type: ignore[arg-type]
        language = query.language or detect_language(query.text)
        allowed = {chunk.chunk_id for chunk in self.chunks if chunk_matches_filters(chunk, query)}
        candidate_k = max(query.candidate_k, query.top_k)
        lexical_ranked = self._lexical(query.text, language, allowed, candidate_k)
        dense_ranked = self._dense(query.text, allowed, candidate_k)
        lexical_rank = {
            chunk_id: rank for rank, (chunk_id, _) in enumerate(lexical_ranked, start=1)
        }
        dense_rank = {chunk_id: rank for rank, (chunk_id, _) in enumerate(dense_ranked, start=1)}

        mode: RetrievalMode = query.mode
        if mode == "bm25_only":
            fused = [(chunk_id, score) for chunk_id, score in lexical_ranked]
        elif mode == "dense_only":
            fused = [(chunk_id, score) for chunk_id, score in dense_ranked]
        else:
            fused = reciprocal_rank_fusion(
                [
                    [chunk_id for chunk_id, _ in lexical_ranked],
                    [chunk_id for chunk_id, _ in dense_ranked],
                ]
            )

        rerank_scores: dict[str, float] = {}
        if mode == "hybrid_rrf_rerank" and fused:
            top_ids = [chunk_id for chunk_id, _ in fused[:candidate_k]]
            passages = [self._passage(self.by_id[chunk_id]) for chunk_id in top_ids]
            ranked = self.reranker.rerank(query.text, passages)
            fused = []
            for index, score in ranked:
                chunk_id = top_ids[index]
                rerank_scores[chunk_id] = score
                fused.append((chunk_id, score))

        hits: list[SearchHit] = []
        for rank, (chunk_id, score) in enumerate(fused[: query.top_k], start=1):
            chunk = self.by_id[chunk_id]
            parent_text = expand_to_parent_article(chunk) if query.expand_parent else None
            hits.append(
                SearchHit(
                    chunk=chunk,
                    score=float(score),
                    rank=rank,
                    lexical_rank=lexical_rank.get(chunk_id),
                    dense_rank=dense_rank.get(chunk_id),
                    rerank_score=rerank_scores.get(chunk_id),
                    parent_text=parent_text,
                    matched_text=chunk.text,
                )
            )
        return hits

    def _lexical(
        self,
        text: str,
        language: str,
        allowed: set[str],
        top_k: int,
    ) -> list[tuple[str, float]]:
        tokens = lexical_tokens(text, language)  # type: ignore[arg-type]
        # Cross-lingual BG hits for English questions also need Bulgarian stems.
        if language == "en":
            tokens = list(dict.fromkeys([*tokens, *lexical_tokens(text, "bg")]))
        return self.bm25.search(tokens, top_k=top_k, allowed_ids=allowed)

    def _dense(self, text: str, allowed: set[str], top_k: int) -> list[tuple[str, float]]:
        query_vector = self.embedder.embed_query(text)
        return dense_search(
            query_vector,
            self.embeddings,
            self.chunk_ids,
            top_k=top_k,
            allowed_ids=allowed,
        )

    def _passage(self, chunk: RetrievalChunk) -> str:
        heading = chunk.heading or ""
        return f"{chunk.breadcrumb}\n{heading}\n{chunk.text}".strip()


def _build_bm25(chunks: Sequence[RetrievalChunk]) -> BM25Index:
    from rights_rag.retrieval.lexical import build_bm25_index

    return build_bm25_index(chunks)


def is_effective_on(chunk: RetrievalChunk, as_of: date) -> bool:
    if chunk.effective_from is not None and chunk.effective_from > as_of:
        return False
    return not (chunk.valid_to is not None and chunk.valid_to <= as_of)
