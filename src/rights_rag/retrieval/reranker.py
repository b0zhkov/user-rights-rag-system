"""Cross-encoder reranker providers.

Production uses BAAI/bge-reranker-v2-m3 through a lazy optional import.
Tests and CPU demos use a deterministic lexical overlap reranker that
combines stemmed coverage, phrase overlap, and article-number matches.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from rights_rag.retrieval.lexical import detect_language, lexical_tokens, tokenize

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

_ARTICLE_QUERY_RE = re.compile(
    r"(?:чл\.?|член|article|art\.?)\s*(\d+[a-zа-я]?)",
    re.IGNORECASE,
)
_ARTICLE_PASSAGE_RE = re.compile(
    r"(?:чл\.?|член|article|art\.?)\s*(\d+[a-zа-я]?)",
    re.IGNORECASE,
)

# Coverage (query-token recall) is the main signal. Precision/F1 over-weights
# short passages and colloquial queries that share only a few surface tokens.
COVERAGE_WEIGHT = 0.62
PHRASE_WEIGHT = 0.23
ARTICLE_WEIGHT = 0.15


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


def query_article_numbers(text: str) -> set[str]:
    """Return article numbers explicitly named in a query or passage."""

    return {match.group(1) for match in _ARTICLE_QUERY_RE.finditer(text)}


def stemmed_query_tokens(query: str) -> list[str]:
    """Stem the query in its language and the other MVP language."""

    language = detect_language(query)
    other = "bg" if language == "en" else "en"
    tokens = [
        *lexical_tokens(query, language),
        *lexical_tokens(query, other),
    ]
    if not tokens:
        tokens = tokenize(query)
    return list(dict.fromkeys(token for token in tokens if token))


def _passage_tokens(passage: str, query_language: str) -> list[str]:
    passage_language = detect_language(passage)
    tokens = [
        *lexical_tokens(passage, passage_language),
        *lexical_tokens(passage, query_language),
    ]
    other = "bg" if query_language == "en" else "en"
    tokens.extend(lexical_tokens(passage, other))
    return list(dict.fromkeys(token for token in tokens if token))


def _phrase_overlap(query_tokens: Sequence[str], passage_tokens: Sequence[str]) -> float:
    if len(query_tokens) < 2 or len(passage_tokens) < 2:
        return 0.0
    query_bigrams = {
        (query_tokens[index], query_tokens[index + 1]) for index in range(len(query_tokens) - 1)
    }
    passage_bigrams = {
        (passage_tokens[index], passage_tokens[index + 1])
        for index in range(len(passage_tokens) - 1)
    }
    if not query_bigrams:
        return 0.0
    return len(query_bigrams & passage_bigrams) / len(query_bigrams)


def _article_match(query: str, passage: str) -> float:
    wanted = query_article_numbers(query)
    if not wanted:
        return 0.0
    found = {match.group(1) for match in _ARTICLE_PASSAGE_RE.finditer(passage)}
    return 1.0 if wanted & found else 0.0


def lexical_feature_score(query: str, passage: str) -> float:
    """Score one query-passage pair with stemmed coverage, phrases, and articles."""

    query_tokens = stemmed_query_tokens(query)
    language = detect_language(query)
    passage_token_list = _passage_tokens(passage, language)
    if not query_tokens or not passage_token_list:
        coverage = 0.0
        phrase = 0.0
    else:
        query_set = set(query_tokens)
        passage_set = set(passage_token_list)
        coverage = len(query_set & passage_set) / len(query_set)
        phrase = _phrase_overlap(query_tokens, passage_token_list)
    article = _article_match(query, passage)
    return COVERAGE_WEIGHT * coverage + PHRASE_WEIGHT * phrase + ARTICLE_WEIGHT * article


class LexicalOverlapReranker:
    """Fast deterministic reranker based on stemmed coverage and legal cues."""

    def __init__(self, *, model_name: str = "lexical-overlap-offline") -> None:
        self.model_name = model_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [lexical_feature_score(query, passage) for passage in passages]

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
