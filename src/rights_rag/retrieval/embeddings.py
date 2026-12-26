"""Multilingual dense embedding providers.

The production path loads BAAI/bge-m3 lazily so CI can stay lightweight.
A deterministic hashed n-gram provider is used for tests, offline evaluation,
and CPU-only demos when the real model is not installed.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol

from rights_rag.constants import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, LanguageCode
from rights_rag.retrieval.lexical import detect_language, lexical_tokens, tokenize

# Small bilingual legal lexicon so the offline hashed encoder can still align
# everyday English questions with Bulgarian statutory wording.
BILINGUAL_ALIASES: dict[str, tuple[str, ...]] = {
    "leave": ("отпуск",),
    "holiday": ("отпуск",),
    "vacation": ("отпуск",),
    "salary": ("възнаграждение", "заплата"),
    "wage": ("възнаграждение",),
    "employer": ("работодател",),
    "employee": ("работник", "служител"),
    "dismiss": ("уволнение", "прекратяване"),
    "dismissal": ("уволнение",),
    "notice": ("предизвестие",),
    "flight": ("полет",),
    "cancel": ("отмяна", "отменен"),
    "cancelled": ("отменен", "отмяна"),
    "delay": ("закъснение",),
    "delayed": ("закъснение",),
    "compensation": ("обезщетение",),
    "boarding": ("качване",),
    "refund": ("възстановяване", "сума"),
    "withdraw": ("отказ",),
    "withdrawal": ("отказ",),
    "return": ("връщане", "отказ"),
    "goods": ("стока", "стоки"),
    "defect": ("несъответствие", "дефект"),
    "repair": ("ремонт", "поправка"),
    "consent": ("съгласие",),
    "erasure": ("изтриване",),
    "delete": ("изтриване",),
    "forget": ("забравен", "изтриване"),
    "access": ("достъп",),
    "rectify": ("коригиране",),
    "correct": ("коригиране",),
    "marketing": ("маркетинг", "директно"),
    "data": ("данни",),
    "personal": ("лични",),
    "consumer": ("потребител",),
    "trader": ("търговец",),
    "contract": ("договор",),
    "online": ("разстояние", "онлайн"),
    "distance": ("разстояние",),
    "отпуск": ("leave",),
    "полет": ("flight",),
    "обезщетение": ("compensation",),
    "изтриване": ("erasure", "delete"),
    "съгласие": ("consent",),
    "отказ": ("withdrawal", "withdraw"),
    "стока": ("goods",),
}


class EmbeddingProvider(Protocol):
    """Encode texts into L2-normalised dense vectors."""

    model_name: str
    dimensions: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashEmbeddingProvider:
    """Deterministic hashed bag-of-tokens encoder for offline use."""

    def __init__(
        self,
        *,
        dimensions: int = EMBEDDING_DIMENSIONS,
        model_name: str = "hash-offline-1024",
    ) -> None:
        self.dimensions = dimensions
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        language = detect_language(text)
        features = _hashed_features(text, language)
        vector = [0.0] * self.dimensions
        for feature, weight in features.items():
            index, sign = _feature_index(feature, self.dimensions)
            vector[index] += sign * weight
        return _l2_normalize(vector)


class BgeM3EmbeddingProvider:
    """Lazy BAAI/bge-m3 encoder using FlagEmbedding or sentence-transformers."""

    def __init__(
        self,
        *,
        model_name: str = EMBEDDING_MODEL,
        dimensions: int = EMBEDDING_DIMENSIONS,
        use_fp16: bool = False,
    ) -> None:
        self.model_name = model_name
        self.dimensions = dimensions
        self.use_fp16 = use_fp16
        self._model: object | None = None
        self._backend: str | None = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load()
        if self._backend == "flag":
            encoded = model.encode(  # type: ignore[union-attr]
                list(texts),
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            dense = encoded["dense_vecs"]
            return [_l2_normalize([float(value) for value in row]) for row in dense]
        vectors = model.encode(  # type: ignore[union-attr]
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [[float(value) for value in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def _load(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError:
            BGEM3FlagModel = None  # type: ignore[misc, assignment]
        if BGEM3FlagModel is not None:
            self._model = BGEM3FlagModel(self.model_name, use_fp16=self.use_fp16)
            self._backend = "flag"
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "BAAI/bge-m3 requires optional retrieval dependencies. "
                'Install with: pip install -e ".[retrieval]"'
            ) from exc
        self._model = SentenceTransformer(self.model_name)
        self._backend = "sentence-transformers"
        return self._model


def get_embedding_provider(
    name: str | None = None,
    *,
    allow_real_model: bool = False,
) -> EmbeddingProvider:
    """Return the requested provider, defaulting to the offline hash encoder."""

    selected = (name or "hash").strip().lower()
    if selected in {"bge-m3", "baai/bge-m3", "bge"}:
        if not allow_real_model:
            return HashEmbeddingProvider()
        return BgeM3EmbeddingProvider()
    if selected in {"hash", "offline", "deterministic"}:
        return HashEmbeddingProvider()
    raise ValueError(f"unknown embedding provider: {name}")


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding dimensions must match")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def dense_search(
    query_vector: Sequence[float],
    document_vectors: Sequence[Sequence[float]],
    chunk_ids: Sequence[str],
    *,
    top_k: int = 10,
    allowed_ids: set[str] | None = None,
) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    for chunk_id, vector in zip(chunk_ids, document_vectors, strict=True):
        if allowed_ids is not None and chunk_id not in allowed_ids:
            continue
        scored.append((chunk_id, cosine_similarity(query_vector, vector)))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def _hashed_features(text: str, language: LanguageCode) -> dict[str, float]:
    features: dict[str, float] = {}
    tokens = lexical_tokens(text, language)
    raw_tokens = tokenize(text)
    for token in raw_tokens:
        features[f"raw:{token}"] = features.get(f"raw:{token}", 0.0) + 0.4
        for alias in BILINGUAL_ALIASES.get(token, ()):
            features[f"tok:{alias}"] = features.get(f"tok:{alias}", 0.0) + 1.2
            features[f"alias:{alias}"] = features.get(f"alias:{alias}", 0.0) + 1.2
    for token in tokens:
        features[f"tok:{token}"] = features.get(f"tok:{token}", 0.0) + 1.0
        for alias in BILINGUAL_ALIASES.get(token, ()):
            features[f"tok:{alias}"] = features.get(f"tok:{alias}", 0.0) + 1.2
            features[f"alias:{alias}"] = features.get(f"alias:{alias}", 0.0) + 1.2
        if len(token) >= 5:
            for index in range(len(token) - 2):
                gram = token[index : index + 3]
                features[f"g:{gram}"] = features.get(f"g:{gram}", 0.0) + 0.25
    return features


def _feature_index(feature: str, dimensions: int) -> tuple[int, float]:
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "little") % dimensions
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return index, sign


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [value / norm for value in vector]
