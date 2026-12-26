"""Grounded structured generation with an OpenAI-compatible LLM or extractive fallback."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from rights_rag.config import Settings, get_settings
from rights_rag.constants import (
    ABSTENTION_BG,
    ABSTENTION_EN,
    AI_TRANSPARENCY_BG,
    AI_TRANSPARENCY_EN,
    DISCLAIMER_BG,
    DISCLAIMER_EN,
    OUT_OF_SCOPE_BG,
    OUT_OF_SCOPE_EN,
    DomainId,
    LanguageCode,
)
from rights_rag.qa.query_pipeline import QueryAnalysis
from rights_rag.retrieval.models import SearchHit
from rights_rag.schemas.answer import (
    Citation,
    ObligationDeadline,
    RightsStatement,
    StructuredAnswer,
)

DEADLINE_RE = re.compile(
    r"(\d+\s*(?:дни|ден|месеца|месец|часа|час|години|година|"
    r"days?|months?|hours?|years?)|"
    r"(?:две|two|един|една|one)\s+(?:години|година|years?|месеца|месец|months?)|"
    r"(?:14|twelve|12)\s*(?:дни|days|месеца|months))",
    re.IGNORECASE,
)
SENTENCE_RE = re.compile(r"(?<=[\.\!\?])\s+")
OBLIGATION_MARKERS = (
    "длъжен",
    "трябва",
    "връща",
    "съобщи",
    "потребителят връща",
    "shall send",
    "must",
    "obligation",
    "задължен",
    "не по-късно",
    "without undue delay",
    "предизвест",
    "в срок",
    "shall provide",
    "предоставя",
)
RIGHT_MARKERS = (
    "има право",
    "разполага",
    "може да",
    "получават",
    "shall have",
    "entitled",
    "right to",
    "may ",
    "право на",
)

FOLLOWUPS: dict[str, dict[LanguageCode, tuple[str, ...]]] = {
    "consumer": {
        "bg": (
            "В какъв срок трябва да върна стоката, ако се откажа?",
            "Какво става, ако търговецът не ми върне парите?",
            "Имам ли право на ремонт, ако стоката се развали?",
        ),
        "en": (
            "How long do I have to send the goods back after withdrawing?",
            "What if the trader does not refund me?",
            "Can I ask for repair if the goods break?",
        ),
    },
    "air_passenger": {
        "bg": (
            "Колко е обезщетението според разстоянието на полета?",
            "Каква помощ трябва да получа при дълго чакане?",
            "Мога ли да поискам възстановяване на билета вместо друг полет?",
        ),
        "en": (
            "How much compensation depends on the flight distance?",
            "What care must the airline provide while I wait?",
            "Can I choose a ticket refund instead of re-routing?",
        ),
    },
    "personal_data": {
        "bg": (
            "Как да поискам копие от данните, които пазят за мен?",
            "Мога ли да оттегля съгласието си?",
            "Към кого да се оплача, ако фирмата не отговори?",
        ),
        "en": (
            "How can I get a copy of the data held about me?",
            "Can I withdraw my consent?",
            "Where can I complain if the company does not reply?",
        ),
    },
    "labour": {
        "bg": (
            "Колко е минималният платен годишен отпуск?",
            "Трябва ли да дам предизвестие, ако напусна?",
            "Дължи ли се обезщетение за неизползван отпуск?",
        ),
        "en": (
            "What is the minimum paid annual leave?",
            "Do I have to give notice if I resign?",
            "Am I owed compensation for unused leave?",
        ),
    },
}

NEXT_STEPS: dict[str, dict[LanguageCode, tuple[str, ...]]] = {
    "consumer": {
        "bg": (
            "Първо се обърнете писмено към търговеца с искане по цитираните разпоредби.",
            "Ако няма решение, подайте жалба до Комисията за защита на потребителите.",
        ),
        "en": (
            "Write to the trader first and cite the provisions below.",
            "If the complaint is unresolved, contact the Consumer Protection Commission.",
        ),
    },
    "air_passenger": {
        "bg": (
            "Подайте искане до опериращия въздушен превозвач.",
            "При отказ се обърнете към Главна дирекция "
            "„Гражданска въздухоплавателна администрация“.",
        ),
        "en": (
            "Submit the claim to the operating air carrier.",
            "If refused, contact the national aviation authority (DG CAA in Bulgaria).",
        ),
    },
    "personal_data": {
        "bg": (
            "Изпратете искането до администратора на лични данни.",
            "Ако няма отговор, можете да сезирате Комисията за защита на личните данни.",
        ),
        "en": (
            "Send the request to the personal-data controller.",
            "If there is no reply, complain to the CPDP or another EU supervisory authority.",
        ),
    },
    "labour": {
        "bg": (
            "Поискайте писмено от работодателя прилагане на цитираните разпоредби.",
            "При спор можете да се обърнете към Главната инспекция по труда.",
        ),
        "en": (
            "Ask the employer in writing to apply the cited provisions.",
            "If the dispute continues, contact the General Labour Inspectorate.",
        ),
    },
}


class LLMProvider(Protocol):
    """Minimal JSON-generation interface for any chat completion backend."""

    def complete_json(self, *, system: str, user: str) -> dict[str, Any]:
        """Return a JSON object produced by the model."""


class OpenAICompatibleProvider:
    """Chat Completions client for any OpenAI-compatible HTTP API."""

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 45.0,
    ) -> None:
        if not api_base or not api_key or not model:
            raise ValueError("LLM_API_BASE, LLM_API_KEY, and LLM_MODEL must all be set")
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def complete_json(self, *, system: str, user: str) -> dict[str, Any]:
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValueError("LLM JSON output must be an object")
        return parsed


def llm_configured(settings: Settings | None = None) -> bool:
    cfg = settings or get_settings()
    return bool(cfg.llm_api_key and cfg.llm_api_base and cfg.llm_model)


def get_llm_provider(settings: Settings | None = None) -> LLMProvider | None:
    cfg = settings or get_settings()
    if not llm_configured(cfg):
        return None
    return OpenAICompatibleProvider(
        api_base=cfg.llm_api_base,
        api_key=cfg.llm_api_key,
        model=cfg.llm_model,
        timeout_seconds=cfg.llm_timeout_seconds,
    )


def disclaimer_for(language: LanguageCode) -> str:
    return DISCLAIMER_BG if language == "bg" else DISCLAIMER_EN


def ai_notice_for(language: LanguageCode) -> str:
    return AI_TRANSPARENCY_BG if language == "bg" else AI_TRANSPARENCY_EN


def abstention_text(language: LanguageCode, *, out_of_scope: bool = False) -> str:
    if out_of_scope:
        return OUT_OF_SCOPE_BG if language == "bg" else OUT_OF_SCOPE_EN
    return ABSTENTION_BG if language == "bg" else ABSTENTION_EN


def citation_from_hit(hit: SearchHit) -> Citation:
    chunk = hit.chunk
    quote = (hit.matched_text or chunk.text).strip()
    if len(quote) > 320:
        quote = quote[:317].rstrip() + "..."
    return Citation(
        act=chunk.act_title,
        article=chunk.article,
        paragraph=chunk.paragraph,
        point=chunk.point or chunk.letter,
        version=chunk.version_label,
        language=chunk.language,
        official_url=chunk.source_url,
        celex=chunk.celex or chunk.document_slug,
        version_date=chunk.version_date,
        quote=quote,
        provision_id=chunk.chunk_id,
        document_slug=chunk.document_slug,
    )


def _split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _looks_like_obligation(text: str) -> bool:
    folded = text.casefold()
    return any(marker in folded for marker in OBLIGATION_MARKERS)


def _looks_like_right(text: str) -> bool:
    folded = text.casefold()
    return any(marker in folded for marker in RIGHT_MARKERS)


def _deadline_from(text: str) -> str | None:
    match = DEADLINE_RE.search(text)
    return match.group(0) if match else None


def _unique_parent_hits(hits: Sequence[SearchHit], language: LanguageCode) -> list[SearchHit]:
    selected: list[SearchHit] = []
    seen: set[tuple[str, str]] = set()
    preferred = [hit for hit in hits if hit.chunk.language == language]
    fallback = [hit for hit in hits if hit.chunk.language != language]
    for hit in [*preferred, *fallback]:
        key = (hit.chunk.document_slug, hit.chunk.article)
        if key in seen:
            continue
        seen.add(key)
        selected.append(hit)
        if len(selected) >= 4:
            break
    return selected


def _plain_claim(hit: SearchHit, language: LanguageCode) -> str:
    heading = hit.chunk.heading or hit.chunk.parent_article_heading
    snippet = (hit.matched_text or hit.chunk.text).strip()
    if language == "bg":
        prefix = f"{hit.chunk.act_title}, член {hit.chunk.article}"
        if heading:
            return f"{prefix} ({heading}): {snippet}"
        return f"{prefix}: {snippet}"
    prefix = f"{hit.chunk.act_title}, Article {hit.chunk.article}"
    if heading:
        return f"{prefix} ({heading}): {snippet}"
    return f"{prefix}: {snippet}"


def generate_extractive_answer(
    analysis: QueryAnalysis,
    hits: Sequence[SearchHit],
) -> StructuredAnswer:
    """Build a structured answer directly from retrieved parent provisions."""

    language = analysis.language
    if analysis.domain == "out_of_scope" or not hits:
        return build_abstention_answer(
            analysis,
            reason="out_of_scope" if analysis.domain == "out_of_scope" else "no_retrieval_hits",
        )

    rights: list[RightsStatement] = []
    obligations: list[ObligationDeadline] = []
    citations: list[Citation] = []
    versions: list[str] = []

    for hit in _unique_parent_hits(hits, language):
        citation = citation_from_hit(hit)
        citations.append(citation)
        if citation.version not in versions:
            versions.append(citation.version)
        parent = hit.parent_text or hit.chunk.parent_article_text or hit.matched_text
        sentences = _split_sentences(parent)
        used = False
        for sentence in sentences:
            claim = sentence if len(sentence) < 400 else sentence[:397] + "..."
            if _looks_like_obligation(sentence):
                obligations.append(
                    ObligationDeadline(
                        text=claim,
                        deadline=_deadline_from(sentence) or _deadline_from(parent),
                        citations=[citation],
                    )
                )
                used = True
            elif _looks_like_right(sentence) or not used:
                rights.append(RightsStatement(text=claim, citations=[citation]))
                used = True
        if not used:
            rights.append(RightsStatement(text=_plain_claim(hit, language), citations=[citation]))
        deadline = _deadline_from(parent)
        if deadline and not any(item.deadline == deadline for item in obligations):
            obligations.append(
                ObligationDeadline(
                    text=(
                        f"Спазвайте срока по цитираната разпоредба: {deadline}."
                        if language == "bg"
                        else f"Observe the deadline stated in the cited provision: {deadline}."
                    ),
                    deadline=deadline,
                    citations=[citation],
                )
            )

    if not rights and not obligations:
        return build_abstention_answer(analysis, reason="no_extractable_claims")

    top = hits[0]
    if language == "bg":
        short = (
            f"Според намерените официални текстове въпросът се урежда основно от "
            f"{top.chunk.act_title}, член {top.chunk.article}."
        )
    else:
        short = (
            f"Based on the retrieved official texts, this question is mainly governed by "
            f"{top.chunk.act_title}, Article {top.chunk.article}."
        )
    if analysis.clarifying_questions:
        extra = (
            " Отговорът може да зависи от уточнението по-долу."
            if language == "bg"
            else " The answer may depend on the clarifying question below."
        )
        short += extra

    domain = analysis.domain if analysis.domain != "out_of_scope" else "consumer"
    followups = list(FOLLOWUPS.get(domain, FOLLOWUPS["consumer"])[language][:3])
    next_steps = list(NEXT_STEPS.get(domain, NEXT_STEPS["consumer"])[language])
    not_covered = []
    if analysis.needs_clarification:
        not_covered.append(
            "Липсват факти, които могат да променят приложимото правило."
            if language == "bg"
            else "Some facts that can change the applicable rule are still missing."
        )

    return StructuredAnswer(
        language=language,
        domain=domain,  # type: ignore[arg-type]
        short_answer=short,
        rights=rights[:6],
        obligations_and_deadlines=obligations[:6],
        next_steps=next_steps,
        citations=_dedupe_citations(citations),
        not_covered=not_covered,
        insufficient_basis=False,
        abstained=False,
        follow_up_questions=followups,
        suggested_followups=followups,
        clarifying_questions=analysis.clarifying_prompts,
        disclaimer=disclaimer_for(language),
        ai_transparency_notice=ai_notice_for(language),
        text_versions=versions,
    )


def build_abstention_answer(
    analysis: QueryAnalysis,
    *,
    reason: str,
) -> StructuredAnswer:
    language = analysis.language
    out_of_scope = analysis.domain == "out_of_scope" or reason == "out_of_scope"
    domain: DomainId | str = "out_of_scope" if out_of_scope else analysis.domain
    next_steps = (
        [
            "Обърнете се към компетентната институция за конкретния случай.",
        ]
        if language == "bg"
        else ["Contact the competent authority for this specific case."]
    )
    not_covered = [
        analysis.out_of_scope_reason or reason,
    ]
    return StructuredAnswer(
        language=language,
        domain=domain,  # type: ignore[arg-type]
        short_answer=abstention_text(language, out_of_scope=out_of_scope),
        next_steps=next_steps,
        not_covered=not_covered,
        insufficient_basis=True,
        abstained=True,
        abstention_reason=reason,
        clarifying_questions=analysis.clarifying_prompts,
        disclaimer=disclaimer_for(language),
        ai_transparency_notice=ai_notice_for(language),
    )


def _dedupe_citations(citations: Sequence[Citation]) -> list[Citation]:
    unique: list[Citation] = []
    seen: set[tuple[str, str, str | None, str]] = set()
    for citation in citations:
        key = (citation.act, citation.article, citation.paragraph, citation.version)
        if key in seen:
            continue
        seen.add(key)
        unique.append(citation)
    return unique


def _context_block(hits: Sequence[SearchHit]) -> str:
    blocks: list[str] = []
    for hit in hits:
        chunk = hit.chunk
        provision_id = f"{chunk.document_slug}|art.{chunk.article}" + (
            f"|para.{chunk.paragraph}" if chunk.paragraph else ""
        )
        parent = hit.parent_text or chunk.parent_article_text
        blocks.append(
            "\n".join(
                [
                    f"ID: {provision_id}",
                    f"Act: {chunk.act_title}",
                    f"CELEX/law: {chunk.celex or chunk.document_slug}",
                    f"Article: {chunk.article}",
                    f"Paragraph: {chunk.paragraph or '-'}",
                    f"Version: {chunk.version_label}",
                    f"URL: {chunk.source_url or '-'}",
                    f"Text: {parent}",
                ]
            )
        )
    return "\n\n".join(blocks)


SYSTEM_PROMPT = """You are a bilingual legal-information assistant for Bulgarian and EU citizens.
Answer ONLY from the supplied official provisions.
Every right or obligation must cite at least one supplied provision ID.
If the texts are insufficient, set insufficient_basis=true and abstained=true.
Do not invent article numbers, quotes, deadlines, or amounts.
Return a single JSON object with keys:
language, domain, short_answer, rights, obligations_and_deadlines, next_steps, citations,
not_covered, insufficient_basis, abstained, abstention_reason, follow_up_questions,
suggested_followups, clarifying_questions.
Citations must include act, article, paragraph, version, language, official_url, celex,
version_date, quote, provision_id, document_slug.
This is general legal information, not legal advice.
"""


def _coerce_citation(raw: dict[str, Any], hits: Sequence[SearchHit]) -> Citation | None:
    article = str(raw.get("article") or "").strip()
    if not article:
        return None
    language = (
        raw.get("language") if raw.get("language") in {"bg", "en"} else hits[0].chunk.language
    )
    version = str(raw.get("version") or (hits[0].chunk.version_label if hits else "")).strip()
    act = str(raw.get("act") or (hits[0].chunk.act_title if hits else "")).strip()
    if not version or not act:
        return None
    try:
        return Citation(
            act=act,
            article=article,
            paragraph=str(raw["paragraph"]) if raw.get("paragraph") else None,
            version=version,
            language=language,  # type: ignore[arg-type]
            official_url=raw.get("official_url") or raw.get("canonical_url"),
            celex=raw.get("celex"),
            quote=raw.get("quote"),
            provision_id=raw.get("provision_id"),
            document_slug=raw.get("document_slug"),
        )
    except Exception:
        return None


def parse_llm_answer(
    payload: dict[str, Any],
    analysis: QueryAnalysis,
    hits: Sequence[SearchHit],
) -> StructuredAnswer:
    language = analysis.language
    citations = []
    for item in payload.get("citations") or []:
        if isinstance(item, dict):
            citation = _coerce_citation(item, hits)
            if citation:
                citations.append(citation)

    def _item_citations(item: dict[str, Any]) -> list[Citation]:
        collected: list[Citation] = []
        for raw in item.get("citations") or []:
            if isinstance(raw, dict):
                citation = _coerce_citation(raw, hits)
                if citation:
                    collected.append(citation)
            elif isinstance(raw, str):
                for hit in hits:
                    token = f"art.{hit.chunk.article}"
                    if token in raw or hit.chunk.chunk_id == raw:
                        collected.append(citation_from_hit(hit))
                        break
        return collected or citations[:1]

    rights: list[RightsStatement] = []
    for item in payload.get("rights") or []:
        if isinstance(item, dict) and item.get("text"):
            item_cites = _item_citations(item)
            if item_cites:
                rights.append(RightsStatement(text=str(item["text"]), citations=item_cites))
        elif isinstance(item, str) and citations:
            rights.append(RightsStatement(text=item, citations=citations[:1]))

    obligations: list[ObligationDeadline] = []
    for item in payload.get("obligations_and_deadlines") or []:
        if isinstance(item, dict) and item.get("text"):
            item_cites = _item_citations(item)
            if item_cites:
                obligations.append(
                    ObligationDeadline(
                        text=str(item["text"]),
                        deadline=item.get("deadline"),
                        consequence_if_missed=item.get("consequence_if_missed"),
                        citations=item_cites,
                    )
                )

    insufficient = bool(payload.get("insufficient_basis") or payload.get("abstained"))
    if insufficient or (not rights and not obligations):
        return build_abstention_answer(
            analysis,
            reason=str(payload.get("abstention_reason") or "llm_insufficient_basis"),
        )

    followups = [
        str(item)
        for item in (payload.get("suggested_followups") or payload.get("follow_up_questions") or [])
        if str(item).strip()
    ][:3]
    if len(followups) < 2 and analysis.domain != "out_of_scope":
        followups = list(FOLLOWUPS[analysis.domain][language][:3])

    domain = payload.get("domain") or analysis.domain
    if domain not in {"consumer", "air_passenger", "personal_data", "labour", "out_of_scope"}:
        domain = analysis.domain

    all_citations = _dedupe_citations(
        [
            *citations,
            *[cite for item in rights for cite in item.citations],
            *[cite for item in obligations for cite in item.citations],
        ]
    )
    return StructuredAnswer(
        language=language,
        domain=domain,  # type: ignore[arg-type]
        short_answer=str(payload.get("short_answer") or analysis.original_question),
        rights=rights,
        obligations_and_deadlines=obligations,
        next_steps=[str(step) for step in payload.get("next_steps") or []],
        citations=all_citations,
        not_covered=[str(item) for item in payload.get("not_covered") or []],
        insufficient_basis=False,
        abstained=False,
        follow_up_questions=followups,
        suggested_followups=followups,
        clarifying_questions=analysis.clarifying_prompts
        or [str(item) for item in payload.get("clarifying_questions") or []],
        disclaimer=disclaimer_for(language),
        ai_transparency_notice=ai_notice_for(language),
        text_versions=list(
            dict.fromkeys(citation.version for citation in all_citations if citation.version)
        ),
    )


def generate_answer(
    analysis: QueryAnalysis,
    hits: Sequence[SearchHit],
    *,
    provider: LLMProvider | None = None,
    force_extractive: bool = False,
) -> tuple[StructuredAnswer, str]:
    """Return a structured answer and the generator mode (`extractive` or `llm`)."""

    if analysis.domain == "out_of_scope":
        return build_abstention_answer(analysis, reason="out_of_scope"), "extractive"

    llm = None if force_extractive else (provider or get_llm_provider())
    if llm is not None and hits:
        user_prompt = (
            f"Language: {analysis.language}\n"
            f"Domain: {analysis.domain}\n"
            f"Original question: {analysis.original_question}\n"
            f"Rewritten query: {analysis.rewritten_query}\n"
            f"Clarifying questions: {analysis.clarifying_prompts}\n\n"
            f"Provisions:\n{_context_block(hits)}"
        )
        try:
            payload = llm.complete_json(system=SYSTEM_PROMPT, user=user_prompt)
            return parse_llm_answer(payload, analysis, hits), "llm"
        except Exception:
            pass
    return generate_extractive_answer(analysis, hits), "extractive"
