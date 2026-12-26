"""Cross-encoder reranker providers.

Production uses BAAI/bge-reranker-v2-m3 through a lazy optional import.
Tests and CPU demos use a deterministic lexical overlap reranker.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from rights_rag.retrieval.lexical import detect_language, lexical_tokens

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


class RerankerProvider(Protocol):
    """Score query-passage pairs; higher is more relevant."""

    model_name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...

    def rerank(
        self,
        query: str,
        passages: Sequence[str],
        *,
        top_k: int | None = None,
    ) -> list[tuple[int, float]]: ...


class LexicalOverlapReranker:
    """Fast deterministic reranker based on stemmed token overlap."""

    def __init__(self, *, model_name: str = "lexical-overlap-offline") -> None:
        self.model_name = model_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        language = detect_language(query)
        query_tokens = set(lexical_tokens(query, language))
        if not query_tokens:
            query_tokens = set(lexical_tokens(query, "en")) | set(lexical_tokens(query, "bg"))
        scores: list[float] = []
        for passage in passages:
            passage_language = detect_language(passage)
            passage_tokens = set(lexical_tokens(passage, passage_language))
            if language != passage_language:
                passage_tokens |= set(lexical_tokens(passage, language))
            if not query_tokens or not passage_tokens:
                scores.append(0.0)
                continue
            overlap = query_tokens & passage_tokens
            precision = len(overlap) / len(passage_tokens)
            recall = len(overlap) / len(query_tokens)
            if precision + recall == 0:
                scores.append(0.0)
            else:
                scores.append(2 * precision * recall / (precision + recall))
        return scores

    def rerank(
        self,
        query: str,
        passages: Sequence[str],
        *,
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        scored = list(enumerate(self.score(query, passages)))
        scored.sort(key=lambda item: item[1], reverse=True)
        if top_k is not None:
            return scored[:top_k]
        return scored


class BgeRerankerV2M3:
    """Lazy BAAI/bge-reranker-v2-m3 cross-encoder."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_RERANKER_MODEL,
        use_fp16: bool = False,
    ) -> None:
        self.model_name = model_name
        self.use_fp16 = use_fp16
        self._model: object | None = None
        self._backend: str | None = None

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        model = self._load()
        pairs = [[query, passage] for passage in passages]
        if self._backend == "flag":
            raw = model.compute_score(pairs, normalize=True)  # type: ignore[union-attr]
            if isinstance(raw, float):
                return [float(raw)]
            return [float(value) for value in raw]
        raw = model.predict(pairs)  # type: ignore[union-attr]
        return [float(value) for value in raw]

    def rerank(
        self,
        query: str,
        passages: Sequence[str],
        *,
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        scored = list(enumerate(self.score(query, passages)))
        scored.sort(key=lambda item: item[1], reverse=True)
        if top_k is not None:
            return scored[:top_k]
        return scored

    def _load(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from FlagEmbedding import FlagReranker
        except ImportError:
            FlagReranker = None  # type: ignore[misc, assignment]
        if FlagReranker is not None:
            self._model = FlagReranker(self.model_name, use_fp16=self.use_fp16)
            self._backend = "flag"
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "BAAI/bge-reranker-v2-m3 requires optional retrieval dependencies. "
                'Install with: pip install -e ".[retrieval]"'
            ) from exc
        self._model = CrossEncoder(self.model_name)
        self._backend = "sentence-transformers"
        return self._model


def get_reranker_provider(
    name: str | None = None,
    *,
    allow_real_model: bool = False,
) -> RerankerProvider:
    selected = (name or "lexical").strip().lower()
    if selected in {"bge-reranker-v2-m3", "baai/bge-reranker-v2-m3", "bge"}:
        if not allow_real_model:
            return LexicalOverlapReranker()
        return BgeRerankerV2M3()
    if selected in {"lexical", "offline", "overlap"}:
        return LexicalOverlapReranker()
    raise ValueError(f"unknown reranker provider: {name}")
