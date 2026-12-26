"""Shared legal-product constants used by the API contract and tests."""

from typing import Final, Literal

LanguageCode = Literal["bg", "en"]
DomainId = Literal["consumer", "air_passenger", "personal_data", "labour"]
Jurisdiction = Literal["EU", "BG"]

DISCLAIMER_BG: Final[str] = (
    "Системата дава обща правна информация въз основа на посочените официални "
    "текстове към посочената дата. Това не е правен съвет. За конкретен случай "
    "се обърнете към адвокат или компетентната институция."
)

DISCLAIMER_EN: Final[str] = (
    "This system provides general legal information based on the cited official "
    "texts as of the stated date. It is not legal advice. For a specific case, "
    "consult a lawyer or the competent authority."
)

AI_TRANSPARENCY_BG: Final[str] = (
    "Вие взаимодействате с ИИ система, а не с човек (чл. 50 от Акта за изкуствения интелект)."
)

AI_TRANSPARENCY_EN: Final[str] = (
    "You are interacting with an AI system, not a human (EU AI Act, Article 50)."
)

ABSTENTION_BG: Final[str] = (
    "Не намерих достатъчно основание в наличните текстове. "
    "Обърнете се към компетентната институция за конкретния случай."
)

ABSTENTION_EN: Final[str] = (
    "I could not find sufficient basis in the available texts. "
    "Please contact the competent authority for this specific case."
)

OUT_OF_SCOPE_BG: Final[str] = (
    "Този въпрос е извън обхвата на системата. Покриваме потребителски права, "
    "права на пътниците във въздушния транспорт, лични данни и основни трудови права."
)

OUT_OF_SCOPE_EN: Final[str] = (
    "This question is outside the system's scope. We cover consumer rights, "
    "air passenger rights, personal data, and basic labour rights."
)

RIGHTS_HEADING_BG: Final[str] = "Вашите права"
RIGHTS_HEADING_EN: Final[str] = "Your rights"
OBLIGATIONS_HEADING_BG: Final[str] = "Вашите задължения и срокове"
OBLIGATIONS_HEADING_EN: Final[str] = "Your obligations and deadlines"

EMBEDDING_MODEL: Final[str] = "BAAI/bge-m3"
EMBEDDING_DIMENSIONS: Final[int] = 1024

MVP_DOMAIN_IDS: Final[tuple[DomainId, ...]] = (
    "consumer",
    "air_passenger",
    "personal_data",
    "labour",
)

REQUIRED_EU_CELEX: Final[tuple[str, ...]] = (
    "32016R0679",
    "32004R0261",
    "32011L0083",
    "32019L0771",
)
