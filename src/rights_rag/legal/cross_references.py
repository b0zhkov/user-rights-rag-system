"""Curated, offline EU ↔ Bulgarian transposition and enforcement registry."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from rights_rag.constants import DomainId

Relationship = Literal["transposes_directive", "supplements_regulation", "national_enforcement"]

_CONSOLIDATED_CELEX_RE = re.compile(r"^0(\d{4}[A-Z]\d{4})(?:-|$)")
_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+", re.UNICODE)


class CrossReferenceError(ValueError):
    """Raised when the curated registry is missing or invalid."""


class NationalReference(BaseModel):
    """Verified Bulgarian transposition or enforcement pointer for a cited provision."""

    relationship: Relationship
    act_short_bg: str = Field(min_length=1)
    act_short_en: str = Field(min_length=1)
    act_title_bg: str = Field(min_length=1)
    act_title_en: str = Field(min_length=1)
    provision_bg: str = Field(min_length=1)
    provision_en: str = Field(min_length=1)
    authority_bg: str = Field(min_length=1)
    authority_en: str = Field(min_length=1)
    authority_url: str = Field(min_length=1)
    note_bg: str = Field(min_length=1)
    note_en: str = Field(min_length=1)
    eu_celex: str | None = None
    eu_article: str | None = None
    eu_label_bg: str | None = None
    eu_label_en: str | None = None
    source_document_slug: str | None = None
    source_article: str | None = None
    national_document_slug: str | None = None
    national_article: str | None = None
    directly_applicable: bool = False

    @field_validator(
        "act_short_bg",
        "act_short_en",
        "act_title_bg",
        "act_title_en",
        "provision_bg",
        "provision_en",
        "authority_bg",
        "authority_en",
        "authority_url",
        "note_bg",
        "note_en",
    )
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped


class QueryAliasMatch(BaseModel):
    """A Bulgarian statute or authority alias detected in a user question."""

    alias: str
    domain: DomainId
    document_slug: str
    eu_document_slug: str | None = None
    expand_terms: list[str] = Field(default_factory=list)
    reverse_articles: dict[str, str] = Field(default_factory=dict)
    national_text_in_corpus: bool = True


class CrossReferenceRegistry(BaseModel):
    schema_version: int
    verified_at: str
    source_policy: str
    acts: list[dict[str, Any]]
    query_aliases: list[dict[str, Any]] = Field(default_factory=list)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_cross_references_path() -> Path:
    candidates = [
        Path.cwd() / "data" / "cross_references.json",
        Path("/app/data/cross_references.json"),
        _repo_root() / "data" / "cross_references.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise CrossReferenceError("cross-reference registry not found: data/cross_references.json")


@lru_cache(maxsize=1)
def load_cross_reference_registry(path: str | None = None) -> CrossReferenceRegistry:
    registry_path = Path(path) if path else resolve_cross_references_path()
    if not registry_path.is_file():
        raise CrossReferenceError(f"cross-reference registry not found: {registry_path}")
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CrossReferenceError(f"invalid JSON in {registry_path}") from exc
    try:
        registry = CrossReferenceRegistry.model_validate(raw)
    except Exception as exc:
        raise CrossReferenceError(str(exc)) from exc
    _assert_registry_integrity(registry)
    return registry


def _assert_registry_integrity(registry: CrossReferenceRegistry) -> None:
    if "lex.bg" in registry.source_policy.casefold() and "do not scrape" not in (
        registry.source_policy.casefold()
    ):
        raise CrossReferenceError("registry must forbid lex.bg scraping")
    seen_ids: set[str] = set()
    for act in registry.acts:
        act_id = str(act.get("id") or "")
        if not act_id:
            raise CrossReferenceError("every registry act must have an id")
        if act_id in seen_ids:
            raise CrossReferenceError(f"duplicate registry act id: {act_id}")
        seen_ids.add(act_id)
        relationship = act.get("relationship")
        if relationship not in {
            "transposes_directive",
            "supplements_regulation",
            "national_enforcement",
        }:
            raise CrossReferenceError(f"invalid relationship for {act_id}")
        for field in (
            "act_short_bg",
            "act_short_en",
            "act_title_bg",
            "act_title_en",
            "authority_bg",
            "authority_en",
            "authority_url",
        ):
            if not str(act.get(field) or "").strip():
                raise CrossReferenceError(f"{act_id} is missing {field}")
        default = act.get("default") or {}
        if not default.get("provision_bg") or not default.get("note_en"):
            raise CrossReferenceError(f"{act_id} is missing a default mapping")


def normalize_celex(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip()
    match = _CONSOLIDATED_CELEX_RE.match(cleaned)
    if match:
        return f"3{match.group(1)}"
    if cleaned.startswith("3") and len(cleaned) >= 9:
        return cleaned[:9] if len(cleaned) > 9 and cleaned[9] == "-" else cleaned
    return cleaned


def _act_matches_key(act: dict[str, Any], key: str) -> bool:
    folded = key.casefold()
    slugs = {str(item).casefold() for item in act.get("document_slugs") or []}
    if folded in slugs:
        return True
    if str(act.get("id") or "").casefold() == folded:
        return True
    celex = normalize_celex(key)
    prefixes = [str(item) for item in act.get("celex_prefixes") or []]
    if act.get("eu_celex") and celex == act.get("eu_celex"):
        return True
    return any(key.startswith(prefix) or (celex or "").startswith(prefix) for prefix in prefixes)


def find_act_entry(
    *,
    document_slug: str | None = None,
    celex: str | None = None,
    act_label: str | None = None,
    registry: CrossReferenceRegistry | None = None,
) -> dict[str, Any] | None:
    loaded = registry or load_cross_reference_registry()
    keys = [item for item in (document_slug, celex, act_label) if item]
    for key in keys:
        for act in loaded.acts:
            if _act_matches_key(act, key):
                return act
    if act_label:
        folded = act_label.casefold()
        for act in loaded.acts:
            titles = {
                str(act.get("act_short_bg") or "").casefold(),
                str(act.get("act_short_en") or "").casefold(),
                str(act.get("act_title_bg") or "").casefold(),
                str(act.get("act_title_en") or "").casefold(),
                str(act.get("eu_label_bg") or "").casefold(),
                str(act.get("eu_label_en") or "").casefold(),
            }
            if folded in titles or any(title and title in folded for title in titles if title):
                return act
    return None


def _article_payload(act: dict[str, Any], article: str | None) -> dict[str, Any]:
    articles = act.get("articles") or {}
    if article and str(article) in articles:
        return dict(articles[str(article)])
    return dict(act.get("default") or {})


def _reference_from_act(
    act: dict[str, Any],
    *,
    article: str | None,
    source_document_slug: str | None,
) -> NationalReference:
    payload = _article_payload(act, article)
    return NationalReference(
        relationship=act["relationship"],
        act_short_bg=act["act_short_bg"],
        act_short_en=act["act_short_en"],
        act_title_bg=act["act_title_bg"],
        act_title_en=act["act_title_en"],
        provision_bg=payload["provision_bg"],
        provision_en=payload["provision_en"],
        authority_bg=act["authority_bg"],
        authority_en=act["authority_en"],
        authority_url=act["authority_url"],
        note_bg=payload.get("note_bg") or act["default"]["note_bg"],
        note_en=payload.get("note_en") or act["default"]["note_en"],
        eu_celex=act.get("eu_celex"),
        eu_article=article if act.get("eu_celex") else None,
        eu_label_bg=act.get("eu_label_bg"),
        eu_label_en=act.get("eu_label_en"),
        source_document_slug=source_document_slug or (act.get("document_slugs") or [None])[0],
        source_article=article,
        national_document_slug=act.get("national_document_slug"),
        national_article=payload.get("national_article"),
        directly_applicable=bool(act.get("directly_applicable")),
    )


def lookup_national_reference(
    *,
    document_slug: str | None = None,
    celex: str | None = None,
    article: str | None = None,
    act_label: str | None = None,
) -> NationalReference | None:
    """Return the verified national reference for one act/article pair, if registered."""

    act = find_act_entry(document_slug=document_slug, celex=celex, act_label=act_label)
    if act is None:
        return None
    return _reference_from_act(
        act,
        article=str(article).strip() if article else None,
        source_document_slug=document_slug,
    )


def lookup_national_references(citations: Sequence[Any]) -> list[NationalReference]:
    """Map verified citations to deduplicated national references, in citation order."""

    found: list[NationalReference] = []
    seen: set[tuple[str, str]] = set()
    for citation in citations:
        reference = lookup_national_reference(
            document_slug=citation.document_slug,
            celex=citation.celex or citation.version,
            article=citation.article,
            act_label=citation.act,
        )
        if reference is None:
            continue
        key = (reference.provision_bg, reference.authority_url)
        if key in seen:
            continue
        seen.add(key)
        found.append(reference)
    return found


def attach_national_references(
    answer: Any,
    *,
    needs_clarification: bool = False,
) -> Any:
    """Attach registry references to a grounded answer; keep them empty otherwise."""

    if (
        answer.abstained
        or answer.insufficient_basis
        or needs_clarification
        or answer.clarifying_questions
    ):
        if answer.national_references:
            return answer.model_copy(update={"national_references": []})
        return answer
    references = lookup_national_references(answer.citations)
    return answer.model_copy(update={"national_references": references})


def _alias_in_question(question: str, alias: str) -> bool:
    folded_alias = alias.casefold().strip()
    if not folded_alias:
        return False
    haystack = question.casefold()
    if " " in folded_alias:
        return folded_alias in haystack
    tokens = {token.casefold() for token in _TOKEN_RE.findall(question)}
    if folded_alias in tokens:
        return True
    # Allow glued forms such as "ЗЗП," while rejecting accidental substrings.
    return bool(re.search(rf"(?<!\w){re.escape(folded_alias)}(?!\w)", haystack, re.UNICODE))


def match_query_aliases(question: str) -> list[QueryAliasMatch]:
    registry = load_cross_reference_registry()
    matches: list[QueryAliasMatch] = []
    seen: set[str] = set()
    for entry in registry.query_aliases:
        for alias in entry.get("aliases") or []:
            if not _alias_in_question(question, str(alias)):
                continue
            key = str(entry.get("document_slug") or alias)
            if key in seen:
                break
            seen.add(key)
            matches.append(
                QueryAliasMatch(
                    alias=str(alias),
                    domain=entry["domain"],
                    document_slug=entry["document_slug"],
                    eu_document_slug=entry.get("eu_document_slug"),
                    expand_terms=list(entry.get("expand_terms") or []),
                    reverse_articles={
                        str(src): str(dst)
                        for src, dst in (entry.get("reverse_articles") or {}).items()
                    },
                    national_text_in_corpus=bool(entry.get("national_text_in_corpus", True)),
                )
            )
            break
    return matches


def corpus_article_pairs(corpus_path: Path | None = None) -> list[tuple[str, str, str | None]]:
    """Return (document_slug, article, celex) pairs from the offline excerpt corpus."""

    path = corpus_path or (_repo_root() / "eval" / "corpus" / "mvp_retrieval_corpus.jsonl")
    pairs: list[tuple[str, str, str | None]] = []
    seen: set[tuple[str, str]] = set()
    celex_by_slug: dict[str, str | None] = {}
    if not path.is_file():
        return pairs
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            slug = str(record.get("document_slug") or "")
            if record.get("record_type") == "document":
                celex_by_slug[slug] = record.get("celex")
                continue
            if record.get("record_type") != "provision" or record.get("level") != "article":
                continue
            article = str(record.get("number") or "")
            key = (slug, article)
            if not slug or not article or key in seen:
                continue
            seen.add(key)
            pairs.append((slug, article, celex_by_slug.get(slug)))
    return pairs
