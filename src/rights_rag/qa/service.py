"""End-to-end /ask orchestration: analyse, retrieve, generate, verify."""

from __future__ import annotations

import time

from rights_rag.config import get_settings
from rights_rag.qa.generator import build_abstention_answer, generate_answer
from rights_rag.qa.query_pipeline import analyze_query
from rights_rag.qa.verifier import verify_answer
from rights_rag.retrieval.models import SearchQuery
from rights_rag.retrieval.service import get_retriever
from rights_rag.schemas.ask import AskRequest, AskResponse, AskTrace, ClarifyingPrompt


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def ask(request: AskRequest) -> AskResponse:
    settings = get_settings()
    total_started = time.perf_counter()

    query_started = time.perf_counter()
    analysis = analyze_query(
        request.question,
        language=request.language,
        domain=request.domain,
        clarifications=request.clarifications,
        conversation_history=request.conversation_history,
    )
    query_ms = _elapsed_ms(query_started)

    retrieval_started = time.perf_counter()
    hits = []
    if analysis.domain != "out_of_scope":
        retriever = get_retriever()
        hits = retriever.search(
            SearchQuery(
                text=analysis.rewritten_query,
                language=analysis.language,
                domain=analysis.domain if analysis.domain != "out_of_scope" else None,
                as_of=request.as_of,
                top_k=request.top_k or settings.ask_top_k,
                mode=request.mode,
                expand_parent=True,
            )
        )
        if analysis.explicit_citations:
            hits = _prefer_explicit_citations(hits, analysis)
    retrieval_ms = _elapsed_ms(retrieval_started)

    generation_started = time.perf_counter()
    if analysis.explicit_citations and not _explicit_citations_found(hits, analysis):
        draft = build_abstention_answer(analysis, reason="requested_article_not_found")
        generator_mode = "extractive"
    else:
        draft, generator_mode = generate_answer(
            analysis,
            hits,
            force_extractive=request.force_extractive,
        )
    generation_ms = _elapsed_ms(generation_started)

    verification_started = time.perf_counter()
    verified = verify_answer(
        draft,
        hits,
        analysis,
        min_score=settings.ask_min_retrieval_score,
    )
    verification_ms = _elapsed_ms(verification_started)

    return AskResponse(
        question=request.question,
        answer=verified.answer,
        trace=AskTrace(
            language=analysis.language,
            domain=analysis.domain,
            original_query=analysis.original_question,
            rewritten_query=analysis.rewritten_query,
            retrieval_mode=request.mode,
            generator_mode=generator_mode,
            retrieved_citation_count=verified.retrieved_citation_count,
            verified_citation_count=verified.verified_citation_count,
            fabricated_removed=verified.fabricated_removed,
            numeric_claims_checked=verified.numeric_claims_checked,
            numeric_mismatches_found=verified.numeric_mismatches_found,
            numeric_mismatches_dropped=verified.numeric_mismatches_dropped,
            history_turns_used=analysis.history_turns_used,
            national_reference_count=len(verified.answer.national_references),
            contextualized_query=analysis.contextualized_query,
            latency_ms={
                "query": query_ms,
                "retrieval": retrieval_ms,
                "generation": generation_ms,
                "verification": verification_ms,
                "total": _elapsed_ms(total_started),
            },
            clarifying_question_ids=[item.id for item in analysis.clarifying_questions],
        ),
        clarifying=[
            ClarifyingPrompt(id=item.id, question=item.question, options=list(item.options))
            for item in analysis.clarifying_questions
        ],
    )


def _explicit_citations_found(hits, analysis) -> bool:
    for item in analysis.explicit_citations:
        matched = any(
            hit.chunk.article == item.article
            and (item.document_slug is None or item.document_slug == hit.chunk.document_slug)
            for hit in hits
        )
        if not matched:
            return False
    return True


def _prefer_explicit_citations(hits, analysis):
    preferred = []
    rest = []
    wanted = {
        (item.document_slug, item.article, item.paragraph) for item in analysis.explicit_citations
    }
    for hit in hits:
        key_article = (hit.chunk.document_slug, hit.chunk.article, hit.chunk.paragraph)
        key_any = (hit.chunk.document_slug, hit.chunk.article, None)
        article_only = any(
            hit.chunk.article == item.article
            and (item.document_slug is None or item.document_slug == hit.chunk.document_slug)
            for item in analysis.explicit_citations
        )
        if key_article in wanted or key_any in wanted or article_only:
            preferred.append(hit)
        else:
            rest.append(hit)
    return [*preferred, *rest]
