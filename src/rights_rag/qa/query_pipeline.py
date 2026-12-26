"""Everyday-user query analysis: language, domain, rewrite, and clarification."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from rights_rag.constants import MVP_DOMAIN_IDS, DomainId, LanguageCode
from rights_rag.legal.cross_references import match_query_aliases
from rights_rag.retrieval.lexical import detect_language
from rights_rag.schemas.ask import MAX_CONVERSATION_TURNS, ConversationTurn

DomainGuess = DomainId | Literal["out_of_scope"]

_WS_RE = re.compile(r"\s+")
_EXPLICIT_BG_RE = re.compile(
    r"(?:чл\.?|член)\s*(\d+[а-яa-z]?)",
    re.IGNORECASE,
)
_EXPLICIT_EN_RE = re.compile(r"\b(?:article|art\.?)\s*(\d+[a-z]?)", re.IGNORECASE)
_PARAGRAPH_RE = re.compile(
    r"(?:ал\.?|алинея|параграф|para(?:graph)?\.?)\s*(\d+)",
    re.IGNORECASE,
)

OUT_OF_SCOPE_TERMS: tuple[str, ...] = (
    "наказателн",
    "престъплен",
    "убийство",
    "кражба",
    "затвор",
    "прокуратур",
    "данък",
    "данъц",
    "ддс",
    "данъчна",
    "развод",
    "издръжка",
    "родителски права",
    "смяна на име",
    "сменя името",
    "имиграц",
    "виза",
    "американск",
    "калифорн",
    "criminal",
    "murder",
    "theft",
    "prison",
    "prosecutor",
    "tax advice",
    "income tax",
    "vat return",
    "divorce",
    "alimony",
    "child custody",
    "change my name",
    "immigration",
    "us law",
    "u.s. law",
    "united states law",
    "california law",
    "american law",
    "traffic fine",
    "speeding ticket",
    "parking ticket",
    "глоба за",
    "пътна глоба",
    "превишена скорост",
    "фиш за",
)

DOMAIN_TERMS: dict[DomainId, tuple[str, ...]] = {
    "consumer": (
        "потребител",
        "стока",
        "стоки",
        "магазин",
        "търговец",
        "онлайн",
        "покупк",
        "рекламац",
        "ззп",
        "кзп",
        "зпцсцупс",
        "зпцсцуп",
        "върна",
        "връщан",
        "отказ от договор",
        "гаранц",
        "пералн",
        "слушалк",
        "несъответств",
        "ремонт",
        "замян",
        "consumer",
        "goods",
        "shop",
        "store",
        "trader",
        "seller",
        "online purchase",
        "refund",
        "withdraw",
        "return the",
        "return a",
        "return my",
        "bought",
        "buy ",
        "warranty",
        "washing machine",
        "headphones",
        "lack of conformity",
        "repair",
        "replacement",
    ),
    "air_passenger": (
        "полет",
        "самолет",
        "авиокомпан",
        "летищ",
        "качене",
        "борд",
        "закъсн",
        "отмен",
        "превозвач",
        "гд гва",
        "гва",
        "згв",
        "flight",
        "airline",
        "airport",
        "boarding",
        "cancelled",
        "canceled",
        "delayed",
        "delay",
        "denied boarding",
        "air carrier",
        "compensation for a cancelled",
    ),
    "personal_data": (
        "лични данни",
        "личните данни",
        "gdpr",
        "орзд",
        "ззлд",
        "кзлд",
        "съгласие",
        "изтри",
        "маркетинг",
        "администратор",
        "субект на данни",
        "personal data",
        "my data",
        "consent",
        "erasure",
        "delete my",
        "right to be forgotten",
        "marketing email",
        "data controller",
        "access to the data",
    ),
    "labour": (
        "отпуск",
        "работодател",
        "шеф",
        "предизвест",
        "уволн",
        "напусн",
        "трудов",
        "заплат",
        "обезщетение за неизползван",
        "leave",
        "employer",
        "boss",
        "resign",
        "notice period",
        "dismiss",
        "fired",
        "labour",
        "labor",
        "annual leave",
        "unused leave",
        "labour code",
        "главна инспекция по труда",
        "инспекция по труда",
    ),
}

REWRITE_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("върна", "връщан", "откажа", "отказ", "return", "withdraw", "cancel the order"),
        (
            "право на отказ",
            "договор от разстояние",
            "14 дни",
            "right of withdrawal",
            "distance contract",
        ),
    ),
    (
        ("счупи", "развали", "дефект", "не работи", "broke", "broken", "defect", "faulty"),
        (
            "несъответствие на стоката",
            "ремонт",
            "замяна",
            "lack of conformity",
            "repair or replacement",
        ),
    ),
    (
        ("не върна парите", "refund", "has not refunded", "не ми върна"),
        ("възстановяване на плащания", "задължения на търговеца", "reimburse"),
    ),
    (
        (
            "плаща връщането",
            "разходи за връщане",
            "cost of returning",
            "pays to send",
            "send the goods back",
        ),
        (
            "преки разходи за връщане",
            "задължения на потребителя",
            "direct cost of returning the goods",
        ),
    ),
    (
        ("отговори на искане", "answer a gdpr", "answer a request", "срок за отговор"),
        ("един месец", "within one month", "Articles 15 to 22"),
    ),
    (
        ("отмениха", "отменен", "cancelled", "canceled", "cancellation"),
        ("отмяна на полет", "обезщетение", "помощ", "cancellation of a flight"),
    ),
    (
        ("закъсня", "закъснение", "delayed", "delay"),
        ("закъснение на полет", "право на обслужване", "flight delay", "assistance"),
    ),
    (
        ("не ме качиха", "отказан достъп", "denied boarding", "not let me board"),
        ("отказан достъп до борда", "denied boarding", "compensation"),
    ),
    (
        ("изтри", "изтрият", "delete", "erasure", "forgotten"),
        ("право на изтриване", "лични данни", "right to erasure", "GDPR Article 17"),
    ),
    (
        ("копие от данните", "copy of the data", "access to", "какви данни"),
        ("право на достъп", "right of access", "GDPR Article 15"),
    ),
    (
        ("маркетинг", "marketing", "имейл", "email"),
        ("право на възражение", "директен маркетинг", "right to object"),
    ),
    (
        ("коригир", "грешни", "correct", "rectif"),
        ("право на коригиране", "right to rectification"),
    ),
    (
        ("съгласие", "consent"),
        ("оттегляне на съгласие", "условия за съгласие", "withdraw consent"),
    ),
    (
        ("отпуск", "leave", "ваканц"),
        ("платен годишен отпуск", "paid annual leave", "обезщетение за неизползван отпуск"),
    ),
    (
        ("предизвест", "напусна", "resign", "notice"),
        ("предизвестие", "прекратяване на трудовия договор", "notice of termination"),
    ),
    (
        ("шеф", "шефа", "boss", "работодател", "employer"),
        ("работодател", "трудово правоотношение", "employer"),
    ),
)

CONSUMER_RETURN_TRIGGERS = (
    "върна",
    "връщан",
    "отказ",
    "return",
    "withdraw",
    "send back",
    "cancel the purchase",
    "cancel an online",
)
CONSUMER_CHANNEL_FACTS = (
    "онлайн",
    "online",
    "от разстояние",
    "distance",
    "магазин",
    "shop",
    "store",
    "in-store",
    "in store",
    "physical",
    "търговския обект",
    "на място",
)
AIR_TRIGGERS = (
    "полет",
    "flight",
    "закъсн",
    "delay",
    "отмен",
    "cancel",
    "обезщет",
    "compensation",
    "denied boarding",
    "не ме качиха",
)
AIR_SCOPE_FACTS = (
    " в ес",
    " eu",
    "eu ",
    "общност",
    "community",
    "извън",
    "non-eu",
    "non eu",
    "third country",
    "европейск",
    "european",
    "софия",
    "sofia",
    "българия",
    "bulgaria",
    "вътрешен",
    "intra-eu",
    "within the eu",
    "в рамките на ес",
    "рамките на ес",
    "на ес",
    "eu flight",
    "eu carrier",
)
LABOUR_DISMISSAL_TRIGGERS = (
    "уволн",
    "съкрати",
    "прекратиха",
    "fired",
    "dismiss",
    "terminated",
    "laid off",
)
LABOUR_DISMISSAL_FACTS = (
    "по мое желание",
    "напуснах",
    "взаимно",
    "предизвест",
    "disciplinary",
    "resignation",
    "notice",
    "mutual",
    "със съгласие",
)

ACT_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("зпцсцупс", "зпцсцуп"), "eu-dir-2019-771"),
    (("ззп", "кзп", "consumer protection"), "bg-zzp"),
    (("ззлд", "кзлд", "personal data protection act"), "bg-zzld"),
    (("кодекс на труда", "labour code", "labor code"), "bg-labour-code"),
    (("гд гва", "гва", "згв"), "eu-reg-261-2004"),
    (("gdpr", "2016/679", "орзд"), "eu-reg-gdpr"),
    (("261/2004",), "eu-reg-261-2004"),
    (("2011/83",), "eu-dir-2011-83"),
    (("2019/771",), "eu-dir-2019-771"),
)

SLUG_DOMAINS: dict[str, DomainId] = {
    "bg-zzp": "consumer",
    "bg-digital-content-sale": "consumer",
    "eu-dir-2011-83": "consumer",
    "eu-dir-2019-771": "consumer",
    "eu-reg-261-2004": "air_passenger",
    "bg-civil-aviation": "air_passenger",
    "eu-reg-gdpr": "personal_data",
    "bg-zzld": "personal_data",
    "bg-labour-code": "labour",
}


class ExplicitCitation(BaseModel):
    article: str
    paragraph: str | None = None
    document_slug: str | None = None
    raw: str


class ClarifyingQuestion(BaseModel):
    id: str
    question: str
    options: list[str] = Field(default_factory=list)


class QueryAnalysis(BaseModel):
    """Normalised everyday question ready for retrieval and generation."""

    original_question: str
    normalized_question: str
    language: LanguageCode
    domain: DomainGuess
    domain_scores: dict[str, float] = Field(default_factory=dict)
    rewritten_query: str
    statutory_terms: list[str] = Field(default_factory=list)
    clarifying_questions: list[ClarifyingQuestion] = Field(default_factory=list)
    explicit_citations: list[ExplicitCitation] = Field(default_factory=list)
    out_of_scope_reason: str | None = None
    needs_clarification: bool = False
    contextualized_query: str = ""
    history_turns_used: int = 0

    @property
    def clarifying_prompts(self) -> list[str]:
        return [item.question for item in self.clarifying_questions]


def normalize_question(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    cleaned = cleaned.replace("ё", "е").replace("Ё", "Е")
    cleaned = cleaned.replace("неще", "не ще").replace("Неще", "Не ще")
    return _WS_RE.sub(" ", cleaned).strip()


def _contains_any(haystack: str, needles: Sequence[str]) -> bool:
    return any(needle in haystack for needle in needles)


def _score_terms(haystack: str, terms: Sequence[str]) -> float:
    score = 0.0
    for term in terms:
        if term in haystack:
            score += 1.0 + min(len(term), 24) / 24.0
    return score


def classify_domain(
    question: str,
    *,
    forced_domain: DomainId | None = None,
) -> tuple[DomainGuess, dict[str, float], str | None]:
    if forced_domain:
        return forced_domain, {forced_domain: 1.0}, None

    haystack = normalize_question(question).casefold()
    scores = {domain: _score_terms(haystack, DOMAIN_TERMS[domain]) for domain in MVP_DOMAIN_IDS}
    out_score = _score_terms(haystack, OUT_OF_SCOPE_TERMS)
    scores["out_of_scope"] = out_score

    best_domain = max(MVP_DOMAIN_IDS, key=lambda domain: scores[domain])
    best_score = scores[best_domain]
    if out_score > 0 and out_score >= best_score:
        return "out_of_scope", scores, "matched_out_of_scope_terms"
    alias_matches = match_query_aliases(question)
    if alias_matches:
        alias_domain = alias_matches[0].domain
        scores[alias_domain] = max(scores.get(alias_domain, 0.0), 1.0)
        if best_score <= 0 or scores[alias_domain] >= best_score:
            return alias_domain, scores, None
    if best_score <= 0:
        for citation in extract_explicit_citations(question):
            if citation.document_slug and citation.document_slug in SLUG_DOMAINS:
                inferred = SLUG_DOMAINS[citation.document_slug]
                scores[inferred] = 1.0
                return inferred, scores, None
        return "out_of_scope", scores, "no_mvp_domain_match"
    return best_domain, scores, None


def rewrite_query(
    question: str,
    *,
    language: LanguageCode,
    domain: DomainGuess,
) -> tuple[str, list[str]]:
    """Expand colloquial phrasing into statutory search terms, keeping the original question."""

    haystack = normalize_question(question).casefold()
    terms: list[str] = []
    if domain != "out_of_scope":
        for triggers, expansions in REWRITE_RULES:
            if _contains_any(haystack, triggers):
                terms.extend(expansions)
        for alias in match_query_aliases(question):
            terms.extend(alias.expand_terms)
            if alias.eu_document_slug:
                terms.append(alias.eu_document_slug)
        if language == "bg":
            terms.append("права задължения срок")
        else:
            terms.append("rights obligations deadline")
    unique_terms = list(dict.fromkeys(term for term in terms if term.casefold() not in haystack))
    rewritten = question.strip()
    if unique_terms:
        rewritten = f"{question.strip()} {' '.join(unique_terms)}"
    return rewritten, unique_terms


def extract_explicit_citations(question: str) -> list[ExplicitCitation]:
    found: list[ExplicitCitation] = []
    haystack = question
    slug = None
    reverse_articles: dict[str, str] = {}
    national_text_in_corpus = True
    alias_matches = match_query_aliases(question)
    if alias_matches:
        primary = alias_matches[0]
        reverse_articles = dict(primary.reverse_articles)
        national_text_in_corpus = primary.national_text_in_corpus
        slug = (
            primary.document_slug
            if primary.national_text_in_corpus
            else (primary.eu_document_slug or primary.document_slug)
        )
    else:
        folded = question.casefold()
        for hints, document_slug in ACT_HINTS:
            if _contains_any(folded, hints):
                slug = document_slug
                break
    matches = [
        *_EXPLICIT_BG_RE.finditer(haystack),
        *_EXPLICIT_EN_RE.finditer(haystack),
    ]
    for match in matches:
        window = haystack[match.end() : match.end() + 24]
        paragraph_match = _PARAGRAPH_RE.search(window)
        article = match.group(1)
        citation_slug = slug
        if reverse_articles and not national_text_in_corpus and article in reverse_articles:
            article = reverse_articles[article]
        found.append(
            ExplicitCitation(
                article=article,
                paragraph=paragraph_match.group(1) if paragraph_match else None,
                document_slug=citation_slug,
                raw=match.group(0),
            )
        )
    unique: list[ExplicitCitation] = []
    seen: set[tuple[str, str | None, str | None]] = set()
    for item in found:
        key = (item.article, item.paragraph, item.document_slug)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def detect_clarifying_questions(
    question: str,
    *,
    language: LanguageCode,
    domain: DomainGuess,
    clarifications: Mapping[str, str] | None = None,
) -> list[ClarifyingQuestion]:
    if domain == "out_of_scope":
        return []
    provided = {key: value for key, value in (clarifications or {}).items() if value}
    haystack = normalize_question(question).casefold()
    questions: list[ClarifyingQuestion] = []

    consumer_needs_channel = (
        domain == "consumer"
        and _contains_any(haystack, CONSUMER_RETURN_TRIGGERS)
        and "purchase_channel" not in provided
        and not _contains_any(haystack, CONSUMER_CHANNEL_FACTS)
    )
    if consumer_needs_channel:
        if language == "bg":
            questions.append(
                ClarifyingQuestion(
                    id="purchase_channel",
                    question="Купихте ли стоката онлайн (от разстояние) или в магазин?",
                    options=["онлайн / от разстояние", "в магазин"],
                )
            )
        else:
            questions.append(
                ClarifyingQuestion(
                    id="purchase_channel",
                    question=(
                        "Did you buy the goods online (distance contract) or in a physical shop?"
                    ),
                    options=["online / distance", "physical shop"],
                )
            )

    air_needs_scope = (
        domain == "air_passenger"
        and _contains_any(haystack, AIR_TRIGGERS)
        and "eu_scope" not in provided
        and not _contains_any(haystack, AIR_SCOPE_FACTS)
    )
    if air_needs_scope:
        if language == "bg":
            questions.append(
                ClarifyingQuestion(
                    id="eu_scope",
                    question=(
                        "Полетът беше ли в рамките на ЕС или с превозвач от ЕС, "
                        "или извън ЕС с превозвач извън ЕС?"
                    ),
                    options=["в рамките на ЕС / превозвач от ЕС", "извън ЕС"],
                )
            )
        else:
            questions.append(
                ClarifyingQuestion(
                    id="eu_scope",
                    question=(
                        "Was the flight within the EU or operated by an EU carrier, "
                        "or outside the EU on a non-EU carrier?"
                    ),
                    options=["EU flight or EU carrier", "outside the EU"],
                )
            )

    labour_needs_type = (
        domain == "labour"
        and _contains_any(haystack, LABOUR_DISMISSAL_TRIGGERS)
        and "termination_type" not in provided
        and not _contains_any(haystack, LABOUR_DISMISSAL_FACTS)
    )
    if labour_needs_type:
        if language == "bg":
            questions.append(
                ClarifyingQuestion(
                    id="termination_type",
                    question=(
                        "Как беше прекратен договорът — по ваше желание, "
                        "от работодателя или по взаимно съгласие?"
                    ),
                    options=["по мое желание", "от работодателя", "по взаимно съгласие"],
                )
            )
        else:
            questions.append(
                ClarifyingQuestion(
                    id="termination_type",
                    question=(
                        "How did the contract end — by your resignation, "
                        "by the employer, or by mutual agreement?"
                    ),
                    options=["resignation", "employer dismissal", "mutual agreement"],
                )
            )

    return questions[:2]


_FOLLOWUP_ANAPHORA_RE = re.compile(
    r"\b(it|this|that|they|them|those|го|я|ги|това|този|тази|тези|онзи)\b",
    re.IGNORECASE,
)
_FOLLOWUP_PREFIXES = (
    "i bought",
    "i purchased",
    "купих",
    "it was",
    "it is",
    "беше",
    "онлайн",
    "online",
    "в магазин",
    "in a shop",
    "in store",
    "physical shop",
    "eu flight",
    "within the eu",
)


class QueryContextualization(BaseModel):
    query: str
    turns_used: int = 0
    used_history: bool = False


def bound_conversation_history(
    history: Sequence[ConversationTurn] | None,
) -> list[ConversationTurn]:
    if not history:
        return []
    return list(history)[-MAX_CONVERSATION_TURNS:]


def _history_user_texts(history: Sequence[ConversationTurn]) -> list[str]:
    return [turn.text for turn in history if turn.role == "user" and turn.text.strip()]


def looks_like_followup(question: str, history: Sequence[ConversationTurn]) -> bool:
    """Return True when the latest user message depends on earlier turns."""

    prior_users = _history_user_texts(history)
    if not prior_users:
        return False
    normalized = normalize_question(question)
    folded = normalized.casefold()
    words = folded.split()
    prior_domain, _scores, _reason = classify_domain(prior_users[0])
    current_domain, _current_scores, _current_reason = classify_domain(normalized)
    if (
        prior_domain != "out_of_scope"
        and current_domain != "out_of_scope"
        and current_domain != prior_domain
    ):
        return False
    if len(words) <= 16 or len(normalized) <= 110:
        return True
    if _FOLLOWUP_ANAPHORA_RE.search(folded):
        return True
    if any(folded.startswith(prefix) for prefix in _FOLLOWUP_PREFIXES):
        return True
    if current_domain == "out_of_scope" and prior_domain != "out_of_scope":
        return True
    return current_domain == prior_domain


def contextualize_query(
    question: str,
    history: Sequence[ConversationTurn] | None = None,
) -> QueryContextualization:
    """Merge prior user intent into a standalone query for short follow-ups."""

    original = normalize_question(question)
    bounded = bound_conversation_history(history)
    if not bounded or not looks_like_followup(original, bounded):
        return QueryContextualization(query=original, turns_used=0, used_history=False)

    parts: list[str] = []
    seen: set[str] = set()
    for text in [*_history_user_texts(bounded), original]:
        cleaned = normalize_question(text)
        key = cleaned.casefold()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        parts.append(cleaned)
    merged = normalize_question(" ".join(parts))
    return QueryContextualization(query=merged, turns_used=len(bounded), used_history=True)


def analyze_query(
    question: str,
    *,
    language: LanguageCode | None = None,
    domain: DomainId | None = None,
    clarifications: Mapping[str, str] | None = None,
    conversation_history: Sequence[ConversationTurn] | None = None,
) -> QueryAnalysis:
    original = question.strip()
    if not original:
        raise ValueError("question must not be blank")
    context = contextualize_query(original, conversation_history)
    working = context.query
    normalized = normalize_question(working)
    detected_language = language or detect_language(normalize_question(original) or normalized)
    guessed_domain, scores, reason = classify_domain(normalized, forced_domain=domain)
    rewritten, terms = rewrite_query(normalized, language=detected_language, domain=guessed_domain)
    clarifying = detect_clarifying_questions(
        normalized,
        language=detected_language,
        domain=guessed_domain,
        clarifications=clarifications,
    )
    if clarifications:
        extra = " ".join(str(value) for value in clarifications.values() if value)
        if extra:
            rewritten = f"{rewritten} {extra}"
    return QueryAnalysis(
        original_question=original,
        normalized_question=normalized,
        language=detected_language,
        domain=guessed_domain,
        domain_scores=scores,
        rewritten_query=rewritten,
        statutory_terms=terms,
        clarifying_questions=clarifying,
        explicit_citations=extract_explicit_citations(normalized),
        out_of_scope_reason=reason,
        needs_clarification=bool(clarifying),
        contextualized_query=working,
        history_turns_used=context.turns_used,
    )
