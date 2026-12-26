"""Strict citation verification and abstention after generation."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from pydantic import BaseModel, Field

from rights_rag.legal.cross_references import attach_national_references
from rights_rag.qa.generator import build_abstention_answer
from rights_rag.qa.numeric import (
    NumericMismatch,
    NumericVerification,
    collect_supported_keys,
    extract_numeric_claims,
)
from rights_rag.qa.query_pipeline import QueryAnalysis
from rights_rag.retrieval.lexical import tokenize
from rights_rag.retrieval.models import SearchHit
from rights_rag.schemas.answer import (
    Citation,
    ObligationDeadline,
    RightsStatement,
    StructuredAnswer,
)

_NON_ALNUM_RE = re.compile(r"[^\w]+", re.UNICODE)


class CitationCheck(BaseModel):
    citation: Citation
    verified: bool
    reason: str
    matched_chunk_id: str | None = None


class VerificationResult(BaseModel):
    answer: StructuredAnswer
    checks: list[CitationCheck] = Field(default_factory=list)
    retrieved_citation_count: int = 0
    verified_citation_count: int = 0
    fabricated_removed: int = 0
    numeric_claims_checked: int = 0
    numeric_mismatches_found: int = 0
    numeric_mismatches_dropped: int = 0
    numeric_mismatches: list[NumericMismatch] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None


def normalize_overlap_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text).casefold()
    cleaned = cleaned.replace("ё", "е")
    return _NON_ALNUM_RE.sub(" ", cleaned).strip()


def quote_overlaps(quote: str, source: str, *, min_ratio: float = 0.55) -> bool:
    """Return True when a quote is grounded in the retrieved provision text."""

    needle = normalize_overlap_text(quote).rstrip(".")
    haystack = normalize_overlap_text(source)
    if not needle or not haystack:
        return False
    if needle in haystack:
        return True
    # Truncated extractive quotes end with an ellipsis.
    if needle.endswith("..."):
        needle = needle[:-3].strip()
        if needle and needle in haystack:
            return True
    quote_tokens = [token for token in tokenize(quote) if len(token) > 2]
    source_tokens = set(tokenize(source))
    if not quote_tokens:
        return False
    overlap = sum(1 for token in quote_tokens if token in source_tokens)
    return (overlap / len(quote_tokens)) >= min_ratio


def _act_matches(citation: Citation, hit: SearchHit) -> bool:
    chunk = hit.chunk
    candidates = {
        chunk.act_title.casefold(),
        chunk.act_title_bg.casefold(),
        (chunk.act_title_en or "").casefold(),
        chunk.document_slug.casefold(),
        (chunk.celex or "").casefold(),
        chunk.version_label.casefold(),
    }
    values = {
        citation.act.casefold(),
        (citation.celex or "").casefold(),
        (citation.document_slug or "").casefold(),
        citation.version.casefold(),
    }
    if citation.provision_id and citation.provision_id == chunk.chunk_id:
        return True
    if citation.document_slug and citation.document_slug == chunk.document_slug:
        return True
    if citation.celex and chunk.celex and citation.celex == chunk.celex:
        return True
    return bool(values & candidates - {""})


def _paragraph_matches(citation: Citation, hit: SearchHit) -> bool:
    if not citation.paragraph:
        return True
    if hit.chunk.paragraph and citation.paragraph == hit.chunk.paragraph:
        return True
    parent = hit.parent_text or hit.chunk.parent_article_text or ""
    markers = (
        f"({citation.paragraph})",
        f"{citation.paragraph}.",
        f"para {citation.paragraph}",
        f"paragraph {citation.paragraph}",
        f"параграф {citation.paragraph}",
        f"ал. {citation.paragraph}",
        f"алинея {citation.paragraph}",
    )
    if any(marker in parent.casefold() for marker in markers):
        return True
    # Parent-expanded hits may carry a different matched paragraph of the same article.
    return hit.chunk.paragraph is None


def find_supporting_hit(citation: Citation, hits: Sequence[SearchHit]) -> SearchHit | None:
    article = str(citation.article).strip()
    for hit in hits:
        if str(hit.chunk.article).strip() != article:
            continue
        if not _act_matches(citation, hit):
            continue
        if not _paragraph_matches(citation, hit):
            continue
        source = " ".join(
            part
            for part in (
                hit.matched_text,
                hit.parent_text,
                hit.chunk.text,
                hit.chunk.parent_article_text,
            )
            if part
        )
        if citation.quote and not quote_overlaps(citation.quote, source):
            continue
        return hit
    return None


def verify_citation(citation: Citation, hits: Sequence[SearchHit]) -> CitationCheck:
    match = find_supporting_hit(citation, hits)
    if match is None:
        return CitationCheck(
            citation=citation,
            verified=False,
            reason="citation_not_in_retrieved_context",
        )
    return CitationCheck(
        citation=citation,
        verified=True,
        reason="matched_retrieved_provision",
        matched_chunk_id=match.chunk.chunk_id,
    )


def _filter_citations(
    citations: Sequence[Citation],
    hits: Sequence[SearchHit],
) -> tuple[list[Citation], list[CitationCheck]]:
    kept: list[Citation] = []
    checks: list[CitationCheck] = []
    seen: set[tuple[str, str, str | None, str]] = set()
    for citation in citations:
        check = verify_citation(citation, hits)
        checks.append(check)
        if not check.verified:
            continue
        key = (citation.act, citation.article, citation.paragraph, citation.version)
        if key in seen:
            continue
        seen.add(key)
        kept.append(citation)
    return kept, checks


def _keep_grounded_rights(
    items: Sequence[RightsStatement],
    hits: Sequence[SearchHit],
) -> tuple[list[RightsStatement], list[CitationCheck]]:
    kept: list[RightsStatement] = []
    checks: list[CitationCheck] = []
    for item in items:
        verified, item_checks = _filter_citations(item.citations, hits)
        checks.extend(item_checks)
        if verified:
            kept.append(item.model_copy(update={"citations": verified}))
    return kept, checks


def _keep_grounded_obligations(
    items: Sequence[ObligationDeadline],
    hits: Sequence[SearchHit],
) -> tuple[list[ObligationDeadline], list[CitationCheck]]:
    kept: list[ObligationDeadline] = []
    checks: list[CitationCheck] = []
    for item in items:
        verified, item_checks = _filter_citations(item.citations, hits)
        checks.extend(item_checks)
        if verified:
            kept.append(item.model_copy(update={"citations": verified}))
    return kept, checks


def _hit_source_text(hit: SearchHit) -> str:
    return " ".join(
        part
        for part in (
            hit.matched_text,
            hit.parent_text,
            hit.chunk.text,
            hit.chunk.parent_article_text,
        )
        if part
    )


def _citation_support_texts(citations: Sequence[Citation], hits: Sequence[SearchHit]) -> list[str]:
    texts: list[str] = []
    for citation in citations:
        match = find_supporting_hit(citation, hits)
        if match is not None:
            texts.append(_hit_source_text(match))
    return texts


def _retrieved_support_texts(hits: Sequence[SearchHit]) -> list[str]:
    return [_hit_source_text(hit) for hit in hits]


def _item_claim_text(item: RightsStatement | ObligationDeadline) -> str:
    parts = [item.text]
    deadline = getattr(item, "deadline", None)
    consequence = getattr(item, "consequence_if_missed", None)
    if deadline:
        parts.append(str(deadline))
    if consequence:
        parts.append(str(consequence))
    return " ".join(parts)


def verify_numeric_claims(
    rights: Sequence[RightsStatement],
    obligations: Sequence[ObligationDeadline],
    hits: Sequence[SearchHit],
) -> tuple[list[RightsStatement], list[ObligationDeadline], NumericVerification]:
    """Drop rights/obligations whose numeric claims are not in cited or retrieved parents."""

    retrieved_keys = collect_supported_keys(_retrieved_support_texts(hits))
    kept_rights: list[RightsStatement] = []
    kept_obligations: list[ObligationDeadline] = []
    report = NumericVerification()

    def _check_item(
        item: RightsStatement | ObligationDeadline,
        *,
        item_kind: str,
    ) -> bool:
        cited_keys = collect_supported_keys(_citation_support_texts(item.citations, hits))
        supported = cited_keys | retrieved_keys
        claims = extract_numeric_claims(_item_claim_text(item))
        report.claims_checked += len(claims)
        unsupported = [claim for claim in claims if claim.key not in supported]
        if not unsupported:
            return True
        report.mismatches_found += len(unsupported)
        for claim in unsupported:
            report.mismatches.append(
                NumericMismatch(
                    claim=claim.raw,
                    canonical=claim.canonical(),
                    item_kind=item_kind,
                    item_text=item.text,
                )
            )
        return False

    for item in rights:
        if _check_item(item, item_kind="right"):
            kept_rights.append(item)
        else:
            report.mismatches_dropped += 1
    for item in obligations:
        if _check_item(item, item_kind="obligation"):
            kept_obligations.append(item)
        else:
            report.mismatches_dropped += 1
    return kept_rights, kept_obligations, report


def retrieval_below_threshold(
    hits: Sequence[SearchHit],
    *,
    min_score: float,
) -> bool:
    if not hits:
        return True
    top = hits[0]
    score = top.rerank_score if top.rerank_score is not None else top.score
    return score < min_score


def verify_answer(
    answer: StructuredAnswer,
    hits: Sequence[SearchHit],
    analysis: QueryAnalysis,
    *,
    min_score: float = 0.01,
) -> VerificationResult:
    """Drop fabricated citations and abstain when nothing verified remains."""

    retrieved_count = len(
        {(hit.chunk.document_slug, hit.chunk.article, hit.chunk.paragraph) for hit in hits}
    )

    if analysis.domain == "out_of_scope":
        abstained = attach_national_references(
            build_abstention_answer(analysis, reason="out_of_scope"),
            needs_clarification=analysis.needs_clarification,
        )
        return VerificationResult(
            answer=abstained,
            retrieved_citation_count=retrieved_count,
            verified_citation_count=0,
            abstained=True,
            abstention_reason="out_of_scope",
        )

    if retrieval_below_threshold(hits, min_score=min_score):
        abstained = attach_national_references(
            build_abstention_answer(analysis, reason="retrieval_below_threshold"),
            needs_clarification=analysis.needs_clarification,
        )
        return VerificationResult(
            answer=abstained,
            retrieved_citation_count=retrieved_count,
            verified_citation_count=0,
            abstained=True,
            abstention_reason="retrieval_below_threshold",
        )

    rights, right_checks = _keep_grounded_rights(answer.rights, hits)
    obligations, obligation_checks = _keep_grounded_obligations(
        answer.obligations_and_deadlines, hits
    )
    rights, obligations, numeric = verify_numeric_claims(rights, obligations, hits)
    citations, citation_checks = _filter_citations(answer.citations, hits)
    checks = [*right_checks, *obligation_checks, *citation_checks]
    fabricated = sum(1 for check in checks if not check.verified)

    surviving_citations = [
        citation for item in [*rights, *obligations] for citation in item.citations
    ]
    if numeric.mismatches_dropped:
        verified_pool = surviving_citations
    else:
        verified_pool = citations or surviving_citations
    # Deduplicate the rebuilt citation list from surviving claims.
    rebuilt: list[Citation] = []
    seen: set[tuple[str, str, str | None, str]] = set()
    for citation in verified_pool:
        key = (citation.act, citation.article, citation.paragraph, citation.version)
        if key in seen:
            continue
        seen.add(key)
        rebuilt.append(citation)

    if answer.insufficient_basis:
        return VerificationResult(
            answer=attach_national_references(
                answer,
                needs_clarification=analysis.needs_clarification,
            ),
            checks=checks,
            retrieved_citation_count=retrieved_count,
            verified_citation_count=len(rebuilt),
            fabricated_removed=fabricated,
            numeric_claims_checked=numeric.claims_checked,
            numeric_mismatches_found=numeric.mismatches_found,
            numeric_mismatches_dropped=numeric.mismatches_dropped,
            numeric_mismatches=numeric.mismatches,
            abstained=True,
            abstention_reason=answer.abstention_reason or "generator_abstained",
        )

    if not rebuilt or (not rights and not obligations):
        reason = (
            "unsupported_numeric_claims"
            if numeric.mismatches_dropped and not rights and not obligations
            else "no_verified_citations"
        )
        abstained = attach_national_references(
            build_abstention_answer(analysis, reason=reason),
            needs_clarification=analysis.needs_clarification,
        )
        return VerificationResult(
            answer=abstained,
            checks=checks,
            retrieved_citation_count=retrieved_count,
            verified_citation_count=0,
            fabricated_removed=fabricated,
            numeric_claims_checked=numeric.claims_checked,
            numeric_mismatches_found=numeric.mismatches_found,
            numeric_mismatches_dropped=numeric.mismatches_dropped,
            numeric_mismatches=numeric.mismatches,
            abstained=True,
            abstention_reason=reason,
        )

    verified_answer = attach_national_references(
        answer.model_copy(
            update={
                "rights": rights,
                "obligations_and_deadlines": obligations,
                "citations": rebuilt,
                "insufficient_basis": False,
                "abstained": False,
                "abstention_reason": None,
                "clarifying_questions": analysis.clarifying_prompts or answer.clarifying_questions,
                "national_references": [],
            }
        ),
        needs_clarification=analysis.needs_clarification,
    )
    return VerificationResult(
        answer=verified_answer,
        checks=checks,
        retrieved_citation_count=retrieved_count,
        verified_citation_count=len(rebuilt),
        fabricated_removed=fabricated,
        numeric_claims_checked=numeric.claims_checked,
        numeric_mismatches_found=numeric.mismatches_found,
        numeric_mismatches_dropped=numeric.mismatches_dropped,
        numeric_mismatches=numeric.mismatches,
        abstained=False,
    )
