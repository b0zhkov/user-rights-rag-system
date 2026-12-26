"""Build the offline Phase 2 retrieval corpus used by eval and tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

from rights_rag.ingestion.models import ParsedDocument, ParsedProvision

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "corpus" / "mvp_retrieval_corpus.jsonl"
RETRIEVED_AT = datetime(2026, 12, 26, tzinfo=UTC)


def provision(
    key: str,
    level: str,
    text: str,
    *,
    number: str | None = None,
    parent_key: str | None = None,
    heading: str | None = None,
    label: str | None = None,
    subdivision_kind: str | None = None,
    language: str = "en",
    ordinal: int = 0,
) -> ParsedProvision:
    return ParsedProvision(
        key=key,
        level=level,  # type: ignore[arg-type]
        number=number,
        label_display=label or key,
        parent_key=parent_key,
        heading=heading,
        text=text,
        subdivision_kind=subdivision_kind,  # type: ignore[arg-type]
        ordinal=ordinal,
        language=language,  # type: ignore[arg-type]
    )


def article_with_paragraphs(
    *,
    article: str,
    heading: str,
    paragraphs: list[tuple[str, str]],
    language: str,
    article_label: str,
    paragraph_kind: str,
    start_ordinal: int,
) -> list[ParsedProvision]:
    items = [
        provision(
            f"art.{article}",
            "article",
            "\n".join(text for _, text in paragraphs),
            number=article,
            heading=heading,
            label=article_label,
            language=language,
            ordinal=start_ordinal,
        )
    ]
    for offset, (number, text) in enumerate(paragraphs, start=1):
        label = (
            f"para {number}"
            if language == "en"
            else (f"ал. {number}" if paragraph_kind == "alineya" else f"параграф {number}")
        )
        items.append(
            provision(
                f"art.{article}/para.{number}",
                "paragraph",
                text,
                number=number,
                parent_key=f"art.{article}",
                label=label,
                subdivision_kind=paragraph_kind,
                language=language,
                ordinal=start_ordinal + offset,
            )
        )
    return items


def document(
    *,
    slug: str,
    jurisdiction: str,
    document_type: str,
    title_bg: str,
    title_en: str | None,
    domains: list[str],
    version_label: str,
    language: str,
    celex: str | None,
    source_url: str,
    provisions: list[ParsedProvision],
    is_in_force: bool = True,
    valid_from: date | str | None = "2016-05-04",
) -> ParsedDocument:
    parsed_from = date.fromisoformat(valid_from) if isinstance(valid_from, str) else valid_from
    return ParsedDocument(
        document_slug=slug,
        jurisdiction=jurisdiction,  # type: ignore[arg-type]
        document_type=document_type,  # type: ignore[arg-type]
        celex=celex,
        title_bg=title_bg,
        title_en=title_en,
        domains=domains,
        version_label=version_label,
        language=language,  # type: ignore[arg-type]
        valid_from=parsed_from,
        is_in_force=is_in_force,
        source_url=source_url,
        retrieved_at=RETRIEVED_AT,
        sha256="eval-corpus",
        content_format="text",
        provisions=provisions,
    )


def eu_consumer_en() -> ParsedDocument:
    provisions: list[ParsedProvision] = []
    ordinal = 0
    articles = [
        (
            "9",
            "Right of withdrawal",
            [
                (
                    "1",
                    "The consumer shall have a period of 14 days to withdraw from a distance "
                    "or off-premises contract, without giving any reason, unless an exception "
                    "applies.",
                ),
                (
                    "2",
                    "The withdrawal period expires after 14 days from the day of the conclusion "
                    "of the contract for services, or from the day the consumer acquires physical "
                    "possession of the goods.",
                ),
            ],
        ),
        (
            "10",
            "Omission of information on the right of withdrawal",
            [
                (
                    "1",
                    "If the trader has not provided the consumer with the information on the right "
                    "of withdrawal, the withdrawal period shall expire 12 months from the end of "
                    "the initial withdrawal period.",
                )
            ],
        ),
        (
            "13",
            "Obligations of the trader in the event of withdrawal",
            [
                (
                    "1",
                    "The trader shall reimburse all payments received from the consumer, including "
                    "the costs of delivery, without undue delay and in any event not later than "
                    "14 days from the day on which he is informed of the consumer's decision to "
                    "withdraw from the contract.",
                )
            ],
        ),
        (
            "14",
            "Obligations of the consumer in the event of withdrawal",
            [
                (
                    "1",
                    "The consumer shall send back the goods or hand them over to the trader "
                    "without undue delay and in any event not later than 14 days from the day "
                    "on which he "
                    "has communicated his decision to withdraw from the contract to the trader. "
                    "The consumer shall bear the direct cost of returning the goods unless the "
                    "trader has agreed to bear them.",
                )
            ],
        ),
    ]
    for article, heading, paragraphs in articles:
        chunk = article_with_paragraphs(
            article=article,
            heading=heading,
            paragraphs=paragraphs,
            language="en",
            article_label=f"Article {article}",
            paragraph_kind="paragraph",
            start_ordinal=ordinal,
        )
        provisions.extend(chunk)
        ordinal += len(chunk)
    return document(
        slug="eu-dir-2011-83",
        jurisdiction="EU",
        document_type="directive",
        title_bg="Директива 2011/83/ЕС относно правата на потребителите",
        title_en="Directive 2011/83/EU on consumer rights",
        domains=["consumer"],
        version_label="02011L0083-20260927",
        language="en",
        celex="02011L0083-20260927",
        source_url="http://publications.europa.eu/resource/celex/02011L0083-20260927",
        provisions=provisions,
        valid_from="2026-09-27",
    )


def eu_consumer_bg() -> ParsedDocument:
    provisions: list[ParsedProvision] = []
    ordinal = 0
    articles = [
        (
            "9",
            "Право на отказ",
            [
                (
                    "1",
                    "Потребителят разполага с 14 дни, за да се откаже от договор от разстояние "
                    "или от договор извън търговския обект, без да посочва причина.",
                ),
                (
                    "2",
                    "Срокът за отказ изтича 14 дни след деня на сключване на договора за услуги "
                    "или след деня, в който потребителят получи стоките.",
                ),
            ],
        ),
        (
            "10",
            "Пропуск да се предостави информация за правото на отказ",
            [
                (
                    "1",
                    "Ако търговецът не е предоставил на потребителя информация за правото на отказ,"
                    "срокът за отказ изтича 12 месеца след края на първоначалния срок за отказ.",
                )
            ],
        ),
        (
            "13",
            "Задължения на търговеца в случай на отказ",
            [
                (
                    "1",
                    "Търговецът възстановява всички плащания, получени от потребителя, включително "
                    "разходите за доставка, без неоправдано забавяне и във всички случаи не "
                    "по-късно "
                    "от 14 дни, считано от деня, в който е бил уведомен за решението на потребителя"
                    "да се откаже от договора.",
                )
            ],
        ),
        (
            "14",
            "Задължения на потребителя в случай на отказ",
            [
                (
                    "1",
                    "Потребителят връща стоките или ги предава на търговеца без неоправдано "
                    "забавяне и във всички случаи не по-късно от 14 дни от деня, в който е съобщил "
                    "на търговеца решението си да се откаже от договора. Потребителят поема "
                    "преките разходи за връщане на стоките, освен когато търговецът е приел да "
                    "ги поеме.",
                )
            ],
        ),
    ]
    for article, heading, paragraphs in articles:
        chunk = article_with_paragraphs(
            article=article,
            heading=heading,
            paragraphs=paragraphs,
            language="bg",
            article_label=f"Член {article}",
            paragraph_kind="paragraph",
            start_ordinal=ordinal,
        )
        provisions.extend(chunk)
        ordinal += len(chunk)
    return document(
        slug="eu-dir-2011-83",
        jurisdiction="EU",
        document_type="directive",
        title_bg="Директива 2011/83/ЕС относно правата на потребителите",
        title_en="Directive 2011/83/EU on consumer rights",
        domains=["consumer"],
        version_label="02011L0083-20260927",
        language="bg",
        celex="02011L0083-20260927",
        source_url="http://publications.europa.eu/resource/celex/02011L0083-20260927",
        provisions=provisions,
        valid_from="2026-09-27",
    )


def sale_of_goods(language: str) -> ParsedDocument:
    if language == "en":
        articles = [
            (
                "10",
                "Liability of the seller",
                [
                    (
                        "1",
                        "The seller shall be liable to the consumer for any lack of conformity "
                        "which exists at the time when the goods were delivered and which becomes "
                        "apparent within two years of that time.",
                    )
                ],
            ),
            (
                "13",
                "Remedies for lack of conformity",
                [
                    (
                        "1",
                        "In the event of a lack of conformity, the consumer shall be entitled to "
                        "have the goods brought into conformity or to receive a proportionate "
                        "reduction in the price, or to terminate the contract.",
                    ),
                    (
                        "2",
                        "The consumer shall first be entitled to repair or replacement of the "
                        "goods.",
                    ),
                ],
            ),
            (
                "14",
                "Repair or replacement of the goods",
                [
                    (
                        "1",
                        "Repair or replacement shall be carried out free of charge, within a "
                        "reasonable period of time and without significant inconvenience to the "
                        "consumer.",
                    )
                ],
            ),
        ]
        heading_article = "Article"
        kind = "paragraph"
    else:
        articles = [
            (
                "10",
                "Отговорност на продавача",
                [
                    (
                        "1",
                        "Продавачът отговаря пред потребителя за всяко несъответствие на стоките, "
                        "което съществува в момента на доставянето им и което се прояви в рамките "
                        "на две години от този момент.",
                    )
                ],
            ),
            (
                "13",
                "Средства за правна защита при несъответствие",
                [
                    (
                        "1",
                        "При несъответствие потребителят има право стоките да бъдат приведени в "
                        "съответствие, да получи пропорционално намаление на цената или да развали "
                        "договора.",
                    ),
                    (
                        "2",
                        "Потребителят има право първо на ремонт или замяна на стоките.",
                    ),
                ],
            ),
            (
                "14",
                "Ремонт или замяна на стоките",
                [
                    (
                        "1",
                        "Ремонтът или замяната се извършват безплатно, в разумен срок и без "
                        "значително неудобство за потребителя.",
                    )
                ],
            ),
        ]
        heading_article = "Член"
        kind = "paragraph"
    provisions: list[ParsedProvision] = []
    ordinal = 0
    for article, heading, paragraphs in articles:
        chunk = article_with_paragraphs(
            article=article,
            heading=heading,
            paragraphs=paragraphs,
            language=language,
            article_label=f"{heading_article} {article}",
            paragraph_kind=kind,
            start_ordinal=ordinal,
        )
        provisions.extend(chunk)
        ordinal += len(chunk)
    return document(
        slug="eu-dir-2019-771",
        jurisdiction="EU",
        document_type="directive",
        title_bg="Директива (ЕС) 2019/771 относно договорите за продажба на стоки",
        title_en="Directive (EU) 2019/771 on contracts for the sale of goods",
        domains=["consumer"],
        version_label="02019L0771-20260731",
        language=language,
        celex="02019L0771-20260731",
        source_url="http://publications.europa.eu/resource/celex/02019L0771-20260731",
        provisions=provisions,
        valid_from="2026-07-31",
    )


def air_passenger(language: str) -> ParsedDocument:
    if language == "en":
        articles = [
            (
                "4",
                "Denied boarding",
                [
                    (
                        "3",
                        "If boarding is denied to passengers against their will, the operating air "
                        "carrier shall immediately compensate them in accordance with Article 7.",
                    )
                ],
            ),
            (
                "5",
                "Cancellation",
                [
                    (
                        "1",
                        "In case of cancellation of a flight, the passengers concerned shall be "
                        "offered assistance by the operating air carrier in accordance with "
                        "Articles 8 and 9 and compensation in accordance with Article 7, unless "
                        "they are informed in time or extraordinary circumstances apply.",
                    )
                ],
            ),
            (
                "6",
                "Delay",
                [
                    (
                        "1",
                        "When an operating air carrier reasonably expects a flight to be delayed "
                        "beyond its scheduled time of departure, it shall offer assistance, and "
                        "after five hours passengers may request reimbursement under Article 8.",
                    )
                ],
            ),
            (
                "7",
                "Right to compensation",
                [
                    (
                        "1",
                        "Passengers shall receive compensation amounting to EUR 250 for all flights"
                        "of 1500 kilometres or less; EUR 400 for intra-Community flights of more "
                        "than 1500 kilometres and other flights between 1500 and 3500 kilometres; "
                        "and EUR 600 for all other flights.",
                    )
                ],
            ),
            (
                "8",
                "Right to reimbursement or re-routing",
                [
                    (
                        "1",
                        "Passengers shall be offered the choice between reimbursement of the ticket"
                        "and re-routing to their final destination under comparable transport "
                        "conditions.",
                    )
                ],
            ),
            (
                "9",
                "Right to care",
                [
                    (
                        "1",
                        "Passengers shall be offered free of charge meals and refreshments, hotel "
                        "accommodation where a stay of one or more nights becomes necessary, and "
                        "transport between the airport and the place of accommodation.",
                    )
                ],
            ),
        ]
        label = "Article"
    else:
        articles = [
            (
                "4",
                "Отказан достъп до борда",
                [
                    (
                        "3",
                        "Ако на пътници бъде отказан достъп до борда против волята им, опериращият "
                        "въздушен превозвач незабавно ги обезщетява в съответствие с член 7.",
                    )
                ],
            ),
            (
                "5",
                "Отмяна на полет",
                [
                    (
                        "1",
                        "При отмяна на полет на засегнатите пътници се предлага помощ от опериращия"
                        "въздушен превозвач съгласно членове 8 и 9 и обезщетение съгласно член 7, "
                        "освен ако са били уведомени своевременно или са налице извънредни "
                        "обстоятелства.",
                    )
                ],
            ),
            (
                "6",
                "Закъснение",
                [
                    (
                        "1",
                        "Когато опериращият въздушен превозвач основателно очаква закъснение на "
                        "полет "
                        "след определеното време на излитане, той предлага помощ, а след пет часа "
                        "пътниците могат да поискат възстановяване по член 8.",
                    )
                ],
            ),
            (
                "7",
                "Право на обезщетение",
                [
                    (
                        "1",
                        "Пътниците получават обезщетение в размер на 250 EUR за всички полети до "
                        "1500 километра; 400 EUR за полети в Общността над 1500 километра и други "
                        "полети между 1500 и 3500 километра; и 600 EUR за всички останали полети.",
                    )
                ],
            ),
            (
                "8",
                "Право на възстановяване на сумата или премаршрутиране",
                [
                    (
                        "1",
                        "На пътниците се предлага избор между възстановяване на стойността на "
                        "билета "
                        "и премаршрутиране до крайния им пункт при сравними транспортни условия.",
                    )
                ],
            ),
            (
                "9",
                "Право на обслужване",
                [
                    (
                        "1",
                        "На пътниците се предлагат безплатно храна и напитки, хотелско настаняване,"
                        "когато се налага престой от една или повече нощувки, и транспорт между "
                        "летището и мястото на настаняване.",
                    )
                ],
            ),
        ]
        label = "Член"
    provisions: list[ParsedProvision] = []
    ordinal = 0
    for article, heading, paragraphs in articles:
        chunk = article_with_paragraphs(
            article=article,
            heading=heading,
            paragraphs=paragraphs,
            language=language,
            article_label=f"{label} {article}",
            paragraph_kind="paragraph",
            start_ordinal=ordinal,
        )
        provisions.extend(chunk)
        ordinal += len(chunk)
    return document(
        slug="eu-reg-261-2004",
        jurisdiction="EU",
        document_type="regulation",
        title_bg="Регламент (ЕО) № 261/2004 относно правата на пътниците във въздушния транспорт",
        title_en="Regulation (EC) No 261/2004 on air passenger rights",
        domains=["air_passenger"],
        version_label="02004R0261-20050217",
        language=language,
        celex="02004R0261-20050217",
        source_url="http://publications.europa.eu/resource/celex/02004R0261-20050217",
        provisions=provisions,
        valid_from="2005-02-17",
    )


def gdpr(language: str) -> ParsedDocument:
    if language == "en":
        articles = [
            (
                "6",
                "Lawfulness of processing",
                [
                    (
                        "1",
                        "Processing shall be lawful only if at least one legal basis applies, "
                        "including consent, contract, legal obligation, vital interests, public "
                        "task, or legitimate interests.",
                    )
                ],
            ),
            (
                "7",
                "Conditions for consent",
                [
                    (
                        "3",
                        "The data subject shall have the right to withdraw his or her consent at "
                        "any time. Withdrawal of consent shall not affect the lawfulness of "
                        "processing based on consent before its withdrawal.",
                    )
                ],
            ),
            (
                "12",
                "Transparent information, communication and modalities for the exercise of the "
                "rights of the data subject",
                [
                    (
                        "3",
                        "The controller shall provide information on action taken on a request "
                        "under Articles 15 to 22 to the data subject without undue delay and in "
                        "any event within one month of receipt of the request.",
                    )
                ],
            ),
            (
                "15",
                "Right of access by the data subject",
                [
                    (
                        "1",
                        "The data subject shall have the right to obtain from the controller "
                        "confirmation as to whether personal data concerning him or her are being "
                        "processed, and access to those personal data and information about the "
                        "processing.",
                    )
                ],
            ),
            (
                "16",
                "Right to rectification",
                [
                    (
                        "1",
                        "The data subject shall have the right to obtain from the controller "
                        "without "
                        "undue delay the rectification of inaccurate personal data concerning him "
                        "or her.",
                    )
                ],
            ),
            (
                "17",
                "Right to erasure (right to be forgotten)",
                [
                    (
                        "1",
                        "The data subject shall have the right to obtain from the controller the "
                        "erasure of personal data concerning him or her without undue delay where "
                        "the personal data are no longer necessary, consent is withdrawn, or the "
                        "data have been unlawfully processed.",
                    )
                ],
            ),
            (
                "21",
                "Right to object",
                [
                    (
                        "2",
                        "Where personal data are processed for direct marketing purposes, the data "
                        "subject shall have the right to object at any time to processing of "
                        "personal data concerning him or her for such marketing.",
                    )
                ],
            ),
            (
                "77",
                "Right to lodge a complaint with a supervisory authority",
                [
                    (
                        "1",
                        "Every data subject shall have the right to lodge a complaint with a "
                        "supervisory authority if he or she considers that the processing of "
                        "personal data relating to him or her infringes this Regulation.",
                    )
                ],
            ),
        ]
        label = "Article"
    else:
        articles = [
            (
                "6",
                "Законосъобразност на обработването",
                [
                    (
                        "1",
                        "Обработването е законосъобразно само ако е приложимо поне едно правно "
                        "основание, включително съгласие, договор, законово задължение, "
                        "жизненоважни "
                        "интереси, обществена задача или легитимни интереси.",
                    )
                ],
            ),
            (
                "7",
                "Условия за съгласие",
                [
                    (
                        "3",
                        "Субектът на данни има право по всяко време да оттегли своето съгласие. "
                        "Оттеглянето на съгласието не засяга законосъобразността на обработването, "
                        "основано на съгласие преди неговото оттегляне.",
                    )
                ],
            ),
            (
                "12",
                "Прозрачна информация, комуникация и условия за упражняването на правата на "
                "субекта на данни",
                [
                    (
                        "3",
                        "Администраторът предоставя на субекта на данни информация относно "
                        "действията, предприети във връзка с искане по членове 15—22, без "
                        "неоправдано забавяне и във всички случаи в срок от един месец от "
                        "получаване на искането.",
                    )
                ],
            ),
            (
                "15",
                "Право на достъп на субекта на данни",
                [
                    (
                        "1",
                        "Субектът на данни има право да получи от администратора потвърждение дали "
                        "се обработват лични данни, свързани с него, и достъп до тези данни и "
                        "информация за обработването.",
                    )
                ],
            ),
            (
                "16",
                "Право на коригиране",
                [
                    (
                        "1",
                        "Субектът на данни има право да поиска от администратора без неоправдано "
                        "забавяне коригиране на неточни лични данни, свързани с него.",
                    )
                ],
            ),
            (
                "17",
                "Право на изтриване (право да бъдеш забравен)",
                [
                    (
                        "1",
                        "Субектът на данни има правото да поиска от администратора изтриване на "
                        "свързаните с него лични данни без неоправдано забавяне, когато данните "
                        "повече не са необходими, съгласието е оттеглено или обработването е "
                        "незаконосъобразно.",
                    )
                ],
            ),
            (
                "21",
                "Право на възражение",
                [
                    (
                        "2",
                        "Когато лични данни се обработват за целите на директния маркетинг, "
                        "субектът "
                        "на данни има право по всяко време да направи възражение срещу "
                        "обработването "
                        "на лични данни за този маркетинг.",
                    )
                ],
            ),
            (
                "77",
                "Право на жалба до надзорен орган",
                [
                    (
                        "1",
                        "Всеки субект на данни има право да подаде жалба до надзорен орган, ако "
                        "счита, че обработването на лични данни, свързани с него, нарушава "
                        "настоящия регламент.",
                    )
                ],
            ),
        ]
        label = "Член"
    provisions: list[ParsedProvision] = []
    ordinal = 0
    for article, heading, paragraphs in articles:
        chunk = article_with_paragraphs(
            article=article,
            heading=heading,
            paragraphs=paragraphs,
            language=language,
            article_label=f"{label} {article}",
            paragraph_kind="paragraph",
            start_ordinal=ordinal,
        )
        provisions.extend(chunk)
        ordinal += len(chunk)
    return document(
        slug="eu-reg-gdpr",
        jurisdiction="EU",
        document_type="regulation",
        title_bg="Регламент (ЕС) 2016/679 (Общ регламент относно защитата на данните)",
        title_en="Regulation (EU) 2016/679 (General Data Protection Regulation)",
        domains=["personal_data"],
        version_label="02016R0679-20160504",
        language=language,
        celex="02016R0679-20160504",
        source_url="http://publications.europa.eu/resource/celex/02016R0679-20160504",
        provisions=provisions,
        valid_from="2016-05-04",
    )


def labour_code() -> ParsedDocument:
    articles = [
        (
            "155",
            "Основен и удължен платен годишен отпуск",
            [
                ("1", "Всеки работник или служител има право на платен годишен отпуск."),
                (
                    "2",
                    "При постъпване на работа за първи път работникът или служителят може да ползва"
                    "платения си годишен отпуск, когато придобие най-малко 4 месеца трудов стаж.",
                ),
                (
                    "3",
                    "При прекратяване на трудовото правоотношение преди придобиване на 4 месеца "
                    "трудов стаж работникът или служителят има право на обезщетение за неползван "
                    "платен годишен отпуск.",
                ),
            ],
        ),
        (
            "156",
            "Размер на платения годишен отпуск",
            [
                (
                    "1",
                    "Размерът на основния платен годишен отпуск е не по-малко от 20 работни дни.",
                )
            ],
        ),
        (
            "224",
            "Обезщетение за неизползван платен годишен отпуск",
            [
                (
                    "1",
                    "При прекратяване на трудовото правоотношение работникът или служителят има "
                    "право на парично обезщетение за неизползвания платен годишен отпуск.",
                )
            ],
        ),
        (
            "326",
            "Предизвестие при прекратяване от работника или служителя",
            [
                (
                    "1",
                    "Работникът или служителят може да прекрати трудовия договор, като отправи "
                    "писмено предизвестие до работодателя. Срокът на предизвестието е 30 дни, "
                    "освен ако страните са уговорили по-дълъг срок, но не повече от 3 месеца.",
                )
            ],
        ),
        (
            "328",
            "Прекратяване на трудовия договор от работодателя с предизвестие",
            [
                (
                    "1",
                    "Работодателят може да прекрати трудовия договор, като отправи писмено "
                    "предизвестие до работника или служителя в сроковете по чл. 326, ал. 2.",
                )
            ],
        ),
    ]
    provisions: list[ParsedProvision] = []
    ordinal = 0
    for article, heading, paragraphs in articles:
        chunk = article_with_paragraphs(
            article=article,
            heading=heading,
            paragraphs=paragraphs,
            language="bg",
            article_label=f"Чл. {article}",
            paragraph_kind="alineya",
            start_ordinal=ordinal,
        )
        provisions.extend(chunk)
        ordinal += len(chunk)
    return document(
        slug="bg-labour-code",
        jurisdiction="BG",
        document_type="code",
        title_bg="Кодекс на труда",
        title_en="Labour Code",
        domains=["labour"],
        version_label="iisda-2026-11-02",
        language="bg",
        celex=None,
        source_url="https://iisda.government.bg/regulatory_file/704_4867",
        provisions=provisions,
        valid_from="2026-11-02",
    )


def consumer_protection_act() -> ParsedDocument:
    articles = [
        (
            "50",
            "Отказ от договор от разстояние",
            [
                (
                    "1",
                    "Потребителят има право да се откаже от договора от разстояние, без да дължи "
                    "обезщетение или неустойка и без да посочва причина, в 14-дневен срок.",
                )
            ],
        ),
        (
            "112",
            "Рекламация за несъответствие",
            [
                (
                    "1",
                    "При несъответствие на потребителската стока с договора за продажба "
                    "потребителят "
                    "има право да предяви рекламация пред търговеца и да поиска ремонт, замяна, "
                    "намаляване на цената или възстановяване на платената сума.",
                )
            ],
        ),
    ]
    provisions: list[ParsedProvision] = []
    ordinal = 0
    for article, heading, paragraphs in articles:
        chunk = article_with_paragraphs(
            article=article,
            heading=heading,
            paragraphs=paragraphs,
            language="bg",
            article_label=f"Чл. {article}",
            paragraph_kind="alineya",
            start_ordinal=ordinal,
        )
        provisions.extend(chunk)
        ordinal += len(chunk)
    return document(
        slug="bg-zzp",
        jurisdiction="BG",
        document_type="law",
        title_bg="Закон за защита на потребителите",
        title_en="Consumer Protection Act",
        domains=["consumer"],
        version_label="zzp-2026-09-24",
        language="bg",
        celex=None,
        source_url="https://dv.parliament.bg",
        provisions=provisions,
        valid_from="2026-09-24",
    )


def personal_data_act() -> ParsedDocument:
    articles = [
        (
            "38",
            "Жалба до Комисията за защита на личните данни",
            [
                (
                    "1",
                    "При нарушаване на правата му по този закон и по Регламент (ЕС) 2016/679 всеки "
                    "субект на данни може да сезира Комисията за защита на личните данни.",
                )
            ],
        )
    ]
    provisions: list[ParsedProvision] = []
    ordinal = 0
    for article, heading, paragraphs in articles:
        chunk = article_with_paragraphs(
            article=article,
            heading=heading,
            paragraphs=paragraphs,
            language="bg",
            article_label=f"Чл. {article}",
            paragraph_kind="alineya",
            start_ordinal=ordinal,
        )
        provisions.extend(chunk)
        ordinal += len(chunk)
    return document(
        slug="bg-zzld",
        jurisdiction="BG",
        document_type="law",
        title_bg="Закон за защита на личните данни",
        title_en="Personal Data Protection Act",
        domains=["personal_data"],
        version_label="zzld-2026-07-31",
        language="bg",
        celex=None,
        source_url="https://dv.parliament.bg",
        provisions=provisions,
        valid_from="2026-07-31",
    )


def all_documents() -> list[ParsedDocument]:
    return [
        eu_consumer_en(),
        eu_consumer_bg(),
        sale_of_goods("en"),
        sale_of_goods("bg"),
        air_passenger("en"),
        air_passenger("bg"),
        gdpr("en"),
        gdpr("bg"),
        labour_code(),
        consumer_protection_act(),
        personal_data_act(),
        air_passenger("en").model_copy(
            update={
                "version_label": "02004R0261-20271023",
                "celex": "02004R0261-20271023",
                "is_in_force": False,
                "valid_from": date(2027, 10, 23),
                "source_url": "http://publications.europa.eu/resource/celex/02004R0261-20271023",
            }
        ),
    ]


def write_corpus(path: Path = OUTPUT) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for document_item in all_documents():
            for record in document_item.to_jsonl_records():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count


if __name__ == "__main__":
    written = write_corpus()
    print(f"wrote {written} records to {OUTPUT}")
