"""Bulgarian and English lexical normalisation, BM25, and PostgreSQL FTS helpers.

PostgreSQL has no built-in Bulgarian Snowball stemmer, so indexing stores
pre-stemmed tokens and queries the `simple` text-search configuration.
An in-memory BM25 index supports offline evaluation, tests, and zero-DB demos.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from rights_rag.constants import LanguageCode
from rights_rag.retrieval.models import RetrievalChunk

TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+(?:-[0-9A-Za-zА-Яа-яЁё]+)?", re.UNICODE)
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")

BG_STOPWORDS = frozenset(
    {
        "а",
        "аз",
        "ако",
        "без",
        "беше",
        "би",
        "бил",
        "била",
        "били",
        "било",
        "в",
        "ви",
        "все",
        "във",
        "ги",
        "го",
        "да",
        "до",
        "е",
        "един",
        "една",
        "едно",
        "за",
        "или",
        "им",
        "има",
        "как",
        "както",
        "като",
        "когато",
        "който",
        "която",
        "което",
        "които",
        "към",
        "ли",
        "ме",
        "ми",
        "му",
        "на",
        "не",
        "ни",
        "но",
        "от",
        "по",
        "при",
        "с",
        "са",
        "се",
        "си",
        "сме",
        "сте",
        "със",
        "така",
        "те",
        "ти",
        "то",
        "това",
        "този",
        "тя",
        "той",
        "тук",
        "ще",
        "че",
        "я",
    }
)

EN_STOPWORDS = frozenset(
    {
        "a",
        "am",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)

# Longest suffixes first so definite articles are stripped before shorter endings.
BG_DEFINITE_SUFFIXES = (
    "ищата",
    "овете",
    "евете",
    "иите",
    "еният",
    "ения",
    "ният",
    "ния",
    "ията",
    "ият",
    "ите",
    "ът",
    "ят",
    "та",
    "то",
    "те",
)
BG_INFLECTION_SUFFIXES = (
    "ове",
    "еве",
    "ища",
    "ия",
    "ие",
    "ии",
    "ен",
    "ов",
    "ев",
    "ин",
    "и",
    "а",
    "я",
)
BG_SHORT_SUFFIXES = frozenset({"и", "а", "я", "о", "е", "ъ", "й"})
BG_ARTICLE_SUFFIXES = frozenset({"та", "то", "те"})

BG_COLLOQUIAL = {
    "шеф": "работодател",
    "шефа": "работодател",
    "шефът": "работодател",
    "шефе": "работодател",
    "началник": "работодател",
    "началника": "работодател",
    "отпуска": "отпуск",
    "отпуската": "отпуск",
    "отпускам": "отпуск",
    "заплата": "възнаграждение",
    "заплатата": "възнаграждение",
    "пари": "обезщетение",
    "самолет": "полет",
    "самолета": "полет",
    "самолетът": "полет",
    "авиокомпания": "превозвач",
    "авиокомпанията": "превозвач",
    "фирма": "администратор",
    "фирмата": "администратор",
    "личниданни": "данни",
    "изтрият": "изтриване",
    "изтрия": "изтриване",
    "изтрие": "изтриване",
    "изтрий": "изтриване",
    "изтриване": "изтриване",
    "коригират": "коригиране",
    "коригира": "коригиране",
}

MIN_BG_STEM = 3
MIN_EN_STEM = 3


def detect_language(text: str) -> LanguageCode:
    """Return bg when the query is mostly Cyrillic, otherwise en."""

    letters = [char for char in text if char.isalpha()]
    if not letters:
        return "en"
    cyrillic = sum(1 for char in letters if CYRILLIC_RE.match(char))
    return "bg" if cyrillic / len(letters) >= 0.3 else "en"


def normalize_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    cleaned = cleaned.replace("ё", "е").replace("Ё", "Е")
    return cleaned.casefold().strip()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def stem_bulgarian(token: str) -> str:
    """Strip common Bulgarian noun/adjective inflections and definite articles."""

    mapped = BG_COLLOQUIAL.get(token, token)
    if mapped != token:
        token = mapped
    if len(token) <= MIN_BG_STEM:
        return token
    stem = _strip_bg_suffix(token, BG_DEFINITE_SUFFIXES, min_stem=MIN_BG_STEM)
    stem = _strip_bg_suffix(stem, BG_INFLECTION_SUFFIXES, min_stem=MIN_BG_STEM)
    return stem or token


def _strip_bg_suffix(token: str, suffixes: tuple[str, ...], *, min_stem: int) -> str:
    for suffix in suffixes:
        remaining = len(token) - len(suffix)
        needed = min_stem + (1 if suffix in BG_SHORT_SUFFIXES else 0)
        if suffix in BG_ARTICLE_SUFFIXES:
            needed = max(needed, 5)
        if token.endswith(suffix) and remaining >= needed:
            return token[: -len(suffix)]
    return token


EN_LEMMAS = {
    "cancelled": "cancel",
    "canceled": "cancel",
    "cancellation": "cancel",
    "compensation": "compens",
    "compensated": "compens",
    "entitled": "entitl",
    "entitlement": "entitl",
    "delayed": "delay",
    "delay": "delay",
}


def stem_english(token: str) -> str:
    if token in EN_LEMMAS:
        return EN_LEMMAS[token]
    if len(token) <= MIN_EN_STEM:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) - 3 >= MIN_EN_STEM:
        return token[:-3]
    if token.endswith("ed") and len(token) - 2 >= MIN_EN_STEM:
        stem = token[:-2]
        if stem.endswith("ell"):
            return stem[:-1]
        return stem
    if token.endswith("es") and len(token) - 2 >= MIN_EN_STEM:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) - 1 >= MIN_EN_STEM:
        return token[:-1]
    return token


def lexical_tokens(text: str, language: LanguageCode | None = None) -> list[str]:
    language = language or detect_language(text)
    stopwords = BG_STOPWORDS if language == "bg" else EN_STOPWORDS
    tokens: list[str] = []
    for raw in tokenize(text):
        if raw in stopwords:
            continue
        stemmed = stem_bulgarian(raw) if language == "bg" else stem_english(raw)
        if stemmed and stemmed not in stopwords:
            tokens.append(stemmed)
    return tokens


def lexical_document(text: str, language: LanguageCode | None = None) -> str:
    """Return a space-joined stemmed representation for FTS or BM25."""

    return " ".join(lexical_tokens(text, language))


def postgres_fts_document_sql() -> str:
    """SQL expression that indexes pre-stemmed chunk text with the simple config."""

    return "to_tsvector('simple', :stemmed_text)"


def postgres_fts_query(text: str, language: LanguageCode | None = None) -> str:
    """Build a simple-config OR query from stemmed tokens."""

    tokens = lexical_tokens(text, language)
    escaped = [_escape_tsquery_token(token) for token in tokens if token]
    if not escaped:
        fallback = tokenize(text)
        escaped = [_escape_tsquery_token(token) for token in fallback if token]
    return " | ".join(escaped)


def postgres_fts_rank_sql() -> str:
    return "ts_rank_cd(chunks.fts_vector, to_tsquery('simple', :tsquery)) AS lexical_score"


def _escape_tsquery_token(token: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-zА-Яа-я]+", "", token)
    return cleaned


@dataclass
class BM25Index:
    """In-memory Okapi BM25 over stemmed lexical documents."""

    k1: float = 1.5
    b: float = 0.75
    chunk_ids: list[str] = field(default_factory=list)
    doc_tokens: list[list[str]] = field(default_factory=list)
    doc_len: list[int] = field(default_factory=list)
    df: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    avgdl: float = 0.0
    _id_to_pos: dict[str, int] = field(default_factory=dict)

    def add(self, chunk_id: str, tokens: Sequence[str]) -> None:
        if chunk_id in self._id_to_pos:
            raise ValueError(f"duplicate chunk id in BM25 index: {chunk_id}")
        token_list = list(tokens)
        self._id_to_pos[chunk_id] = len(self.chunk_ids)
        self.chunk_ids.append(chunk_id)
        self.doc_tokens.append(token_list)
        self.doc_len.append(len(token_list))
        for term in set(token_list):
            self.df[term] += 1
        total = sum(self.doc_len)
        self.avgdl = total / len(self.doc_len) if self.doc_len else 0.0

    def search(
        self,
        query_tokens: Sequence[str],
        *,
        top_k: int = 10,
        allowed_ids: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if not self.chunk_ids or not query_tokens:
            return []
        allowed = set(allowed_ids) if allowed_ids is not None else None
        n_docs = len(self.chunk_ids)
        scores: list[tuple[str, float]] = []
        query_terms = [term for term in query_tokens if term]
        for position, chunk_id in enumerate(self.chunk_ids):
            if allowed is not None and chunk_id not in allowed:
                continue
            score = self._score(query_terms, position, n_docs)
            if score > 0:
                scores.append((chunk_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]

    def _score(self, query_terms: Sequence[str], position: int, n_docs: int) -> float:
        tokens = self.doc_tokens[position]
        if not tokens:
            return 0.0
        tf = Counter(tokens)
        doc_len = self.doc_len[position]
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = self.df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + self.k1 * (1.0 - self.b + self.b * doc_len / (self.avgdl or 1.0))
            score += idf * (freq * (self.k1 + 1.0) / denom)
        return score


def build_bm25_index(chunks: Sequence[RetrievalChunk]) -> BM25Index:
    index = BM25Index()
    for chunk in chunks:
        tokens = lexical_tokens(chunk.text_for_lexical, chunk.language)
        index.add(chunk.chunk_id, tokens)
    return index
