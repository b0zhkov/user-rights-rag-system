const I18N = {
  bg: {
    skip: "Към въпроса",
    eyebrow: "Двуезичен правен асистент",
    title: "Правата ми",
    subtitle: "Права, задължения и срокове с проверени цитати от официални текстове.",
    sources: "Източници и версии",
    traces: "Трасета",
    close: "Затвори",
    aiNotice:
      "Вие взаимодействате с ИИ система, а не с човек (чл. 50 от Акта за изкуствения интелект). Това е информационен асистент, не правен съвет.",
    gdprNotice:
      "Не въвеждайте лични данни — имена, ЕГН, адреси, телефони или номера на договори.",
    askHeading: "Задайте въпрос",
    askHint: "Пишете както говорите. Системата сама преформулира въпроса и показва цитатите.",
    questionLabel: "Вашият въпрос",
    placeholder: "Например: Купих си слушалки онлайн и искам да ги върна след 10 дни.",
    ask: "Попитай",
    asking: "Търся в официалните текстове…",
    rights: "Вашите права",
    obligations: "Вашите задължения и срокове",
    citations: "Проверени цитати",
    clarifying: "Уточняващи въпроси",
    followups: "Предложени следващи въпроси",
    nextSteps: "Следващи стъпки",
    notCovered: "Какво не е покрито",
    abstain: "Системата отказва да отговори",
    excerpt: "Дословен откъс",
    version: "Версия",
    pipeline: "Трасе на обработката",
    rawJson: "Покажи суровия JSON",
    hideJson: "Скрий суровия JSON",
    language: "Език",
    domain: "Област",
    original: "Оригинален въпрос",
    rewritten: "Преформулиран въпрос",
    mode: "Режим на търсене",
    generator: "Генератор",
    retrieved: "Намерени цитати",
    verified: "Проверени цитати",
    latency: "Латентност (ms)",
    tracesHint:
      "Пазят се само последните 50 заявки, с анонимизирани откъси и времена по етапи.",
    emptyTraces: "Все още няма записани трасета.",
    noVersion: "Официален файл без записана консолидирана версия",
    reasonOutOfScope: "Въпросът е извън четирите покрити области.",
    reasonNoHits: "Няма достатъчно намерени разпоредби.",
    reasonNoCitations: "Цитатите не издържаха проверката.",
    domainOutOfScope: "извън обхвата",
    domains: "Области",
    documents: "Актове",
    languages: "Езици",
    verifiedAt: "Проверено на",
    error: "Заявката не успя. Опитайте отново.",
    deadline: "Срок",
    consequence: "Ако срокът бъде пропуснат",
    newConversation: "Нов разговор",
    conversation: "Разговор",
    you: "Вие",
    assistant: "Асистент",
    numericChecked: "Проверени числови твърдения",
    numericDropped: "Премахнати неподкрепени числа",
    historyTurns: "Използвани ходове от разговора",
    contextualized: "Контекстуализиран въпрос",
    reasonNumeric: "Числовите твърдения не съвпаднаха с цитираните текстове.",
    nationalLaw: "Българско законодателство и компетентен орган",
    nationalRefs: "Национални препратки",
    transposedBy: "Въведена в българското право чрез",
    directlyApplicable: "Пряко приложим регламент; национално прилагане чрез",
    nationalAct: "Национален акт",
    competentAuthority: "Компетентен орган",
  },
  en: {
    skip: "Skip to the question",
    eyebrow: "Bilingual legal assistant",
    title: "My Rights",
    subtitle: "Rights, obligations, and deadlines with verified citations from official texts.",
    sources: "Sources & versions",
    traces: "Traces",
    close: "Close",
    aiNotice:
      "You are interacting with an AI system, not a human (EU AI Act, Article 50). This is an informational assistant, not legal advice.",
    gdprNotice:
      "Do not enter personal data — names, national IDs, addresses, phone numbers, or contract numbers.",
    askHeading: "Ask a question",
    askHint: "Write the way you speak. The system rewrites the question and shows the citations.",
    questionLabel: "Your question",
    placeholder: "For example: I bought headphones online and want to return them after 10 days.",
    ask: "Ask",
    asking: "Searching the official texts…",
    rights: "Your rights",
    obligations: "Your obligations and deadlines",
    citations: "Verified citations",
    clarifying: "Clarifying questions",
    followups: "Suggested follow-ups",
    nextSteps: "Next steps",
    notCovered: "Not covered",
    abstain: "The system declines to answer",
    excerpt: "Verbatim excerpt",
    version: "Version",
    pipeline: "Pipeline trace",
    rawJson: "Show raw JSON",
    hideJson: "Hide raw JSON",
    language: "Language",
    domain: "Domain",
    original: "Original query",
    rewritten: "Rewritten query",
    mode: "Retrieval mode",
    generator: "Generator",
    retrieved: "Retrieved citations",
    verified: "Verified citations",
    latency: "Latency (ms)",
    tracesHint:
      "Only the last 50 requests are kept, with anonymized excerpts and per-stage timings.",
    emptyTraces: "No traces recorded yet.",
    noVersion: "Official file without a recorded consolidated version",
    reasonOutOfScope: "The question is outside the four covered domains.",
    reasonNoHits: "No sufficiently relevant provisions were retrieved.",
    reasonNoCitations: "The citations did not survive verification.",
    domainOutOfScope: "out of scope",
    domains: "Domains",
    documents: "Acts",
    languages: "Languages",
    verifiedAt: "Verified at",
    error: "The request failed. Please try again.",
    deadline: "Deadline",
    consequence: "If the deadline is missed",
    newConversation: "New conversation",
    conversation: "Conversation",
    you: "You",
    assistant: "Assistant",
    numericChecked: "Numeric claims checked",
    numericDropped: "Unsupported numbers dropped",
    historyTurns: "Conversation turns used",
    contextualized: "Contextualized query",
    reasonNumeric: "Numeric claims did not match the cited texts.",
    nationalLaw: "Bulgarian Law & Enforcement Authority",
    nationalRefs: "National references",
    transposedBy: "Transposed into Bulgarian law by",
    directlyApplicable: "Directly applicable regulation; national enforcement under",
    nationalAct: "National act",
    competentAuthority: "Competent authority",
  },
};

const SAMPLES = {
  bg: [
    {
      tag: "Потребители",
      question: "Купих си слушалки онлайн и искам да ги върна след 10 дни.",
    },
    {
      tag: "Пътници",
      question: "Отмениха ми полета от София. Имам ли право на обезщетение?",
    },
    { tag: "Лични данни", question: "Искам да ми изтрият личните данни." },
    { tag: "Труд", question: "Колко дни платен годишен отпуск имам?" },
    { tag: "Уточнение", question: "Мога ли да върна стоката?" },
    { tag: "Извън обхвата", question: "Как да си сменя името?" },
  ],
  en: [
    {
      tag: "Consumer",
      question: "I bought headphones online and want to return them after 10 days.",
    },
    {
      tag: "Air passengers",
      question: "My flight from Sofia was cancelled. Am I entitled to compensation?",
    },
    { tag: "Personal data", question: "I want my personal data deleted." },
    { tag: "Labour", question: "How many days of paid annual leave do I have?" },
    { tag: "Clarification", question: "Can I return the goods?" },
    { tag: "Out of scope", question: "How do I change my name?" },
  ],
};

const OPTION_VALUES = {
  purchase_channel: {
    bg: { "онлайн / от разстояние": "online", "в магазин": "shop" },
    en: { "online / distance": "online", "physical shop": "shop" },
  },
  eu_scope: {
    bg: { "в рамките на ЕС / превозвач от ЕС": "eu", "извън ЕС": "non-eu" },
    en: { "EU flight or EU carrier": "eu", "outside the EU": "non-eu" },
  },
  termination_type: {
    bg: {
      "по мое желание": "resignation",
      "от работодателя": "employer",
      "по взаимно съгласие": "mutual",
    },
    en: {
      resignation: "resignation",
      "employer dismissal": "employer",
      "mutual agreement": "mutual",
    },
  },
};

const MAX_HISTORY_TURNS = 6;
const MAX_TURN_CHARS = 800;

const state = {
  lang: "bg",
  lastQuestion: "",
  lastResponse: null,
  clarifications: {},
  history: [],
};

const els = {
  samples: document.getElementById("samples"),
  form: document.getElementById("ask-form"),
  question: document.getElementById("question"),
  askBtn: document.getElementById("ask-btn"),
  status: document.getElementById("status"),
  result: document.getElementById("result"),
  sourcesDrawer: document.getElementById("sources-drawer"),
  tracesDrawer: document.getElementById("traces-drawer"),
  sourcesBody: document.getElementById("sources-body"),
  tracesBody: document.getElementById("traces-body"),
  thread: document.getElementById("thread"),
  resetConversation: document.getElementById("reset-conversation"),
};

function t(key) {
  return I18N[state.lang][key] || key;
}

function applyLanguage(lang) {
  state.lang = lang;
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = t(node.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
    node.setAttribute("placeholder", t(node.dataset.i18nPlaceholder));
  });
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.lang === lang);
  });
  renderSamples();
  renderThread();
  if (state.lastQuestion) {
    els.question.value = state.lastQuestion;
    ask(state.lastQuestion, {
      language: lang,
      clarifications: state.clarifications,
      keepHistory: true,
      replay: true,
    });
  }
}

function boundTurnText(text) {
  return String(text || "")
    .trim()
    .slice(0, MAX_TURN_CHARS);
}

function pushTurn(role, text) {
  const cleaned = boundTurnText(text);
  if (!cleaned) {
    return;
  }
  state.history.push({ role, text: cleaned });
  if (state.history.length > MAX_HISTORY_TURNS) {
    state.history = state.history.slice(-MAX_HISTORY_TURNS);
  }
  renderThread();
}

function renderThread() {
  if (!els.thread) {
    return;
  }
  if (!state.history.length) {
    els.thread.hidden = true;
    els.thread.innerHTML = "";
    return;
  }
  els.thread.hidden = false;
  els.thread.innerHTML = `<h3>${t("conversation")}</h3>${state.history
    .map((turn) => {
      const label = turn.role === "assistant" ? t("assistant") : t("you");
      return `<div class="thread-turn ${escapeHtml(turn.role)}"><strong>${escapeHtml(
        label,
      )}</strong><div>${escapeHtml(turn.text)}</div></div>`;
    })
    .join("")}`;
}

function resetConversation() {
  state.history = [];
  state.lastQuestion = "";
  state.lastResponse = null;
  state.clarifications = {};
  els.question.value = "";
  els.result.hidden = true;
  els.result.innerHTML = "";
  renderThread();
  setStatus("", false);
}

function renderSamples() {
  els.samples.innerHTML = "";
  SAMPLES[state.lang].forEach((sample) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample-btn";
    button.innerHTML = `<small>${escapeHtml(sample.tag)}</small>${escapeHtml(sample.question)}`;
    button.addEventListener("click", () => {
      resetConversation();
      els.question.value = sample.question;
      ask(sample.question);
    });
    els.samples.appendChild(button);
  });
}

function setStatus(message, visible) {
  els.status.hidden = !visible;
  els.status.textContent = message || "";
}

async function ask(question, extra = {}) {
  const trimmed = (question || "").trim();
  if (!trimmed) {
    return;
  }
  state.lastQuestion = trimmed;
  els.askBtn.disabled = true;
  setStatus(t("asking"), true);
  const history = extra.keepHistory === false ? [] : state.history.slice(-MAX_HISTORY_TURNS);
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: trimmed,
        language: extra.language || state.lang || undefined,
        clarifications: extra.clarifications || state.clarifications,
        conversation_history: history,
        force_extractive: false,
      }),
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const payload = await response.json();
    state.lastResponse = payload;
    if (!extra.replay) {
      pushTurn("user", trimmed);
      const assistantText =
        (payload.clarifying && payload.clarifying[0] && payload.clarifying[0].question) ||
        payload.answer.short_answer;
      pushTurn("assistant", assistantText);
    }
    renderAnswer(payload);
    if (!extra.replay) {
      els.question.value = "";
    }
  } catch (error) {
    setStatus(t("error"), true);
    return;
  } finally {
    els.askBtn.disabled = false;
  }
  setStatus("", false);
}

function renderAnswer(payload) {
  const answer = payload.answer;
  const trace = payload.trace;
  els.result.hidden = false;
  const citationItems = (answer.citations || [])
    .map((citation) => renderCitation(citation))
    .join("");
  const rights = (answer.rights || [])
    .map((item) => `<li>${escapeHtml(item.text)}</li>`)
    .join("");
  const obligations = (answer.obligations_and_deadlines || [])
    .map((item) => {
      const deadline = item.deadline
        ? `<div class="meta"><strong>${t("deadline")}:</strong> ${escapeHtml(item.deadline)}</div>`
        : "";
      const consequence = item.consequence_if_missed
        ? `<div class="meta"><strong>${t("consequence")}:</strong> ${escapeHtml(
            item.consequence_if_missed,
          )}</div>`
        : "";
      return `<li>${escapeHtml(item.text)}${deadline}${consequence}</li>`;
    })
    .join("");

  const heading = answer.abstained ? t("abstain") : answer.short_answer;
  els.result.innerHTML = `
    <div class="answer-head">
      <h2>${escapeHtml(heading)}</h2>
      <span class="badge">${escapeHtml(humanizeDomain(answer.domain))} · ${escapeHtml(
        answer.language,
      )}</span>
    </div>
    ${
      answer.abstained
        ? `<div class="abstain"><p>${escapeHtml(answer.short_answer)}</p><p class="meta">${escapeHtml(
            humanizeReason(answer.abstention_reason),
          )}</p></div>`
        : ""
    }
    ${
      rights
        ? `<section class="section"><h3>${t("rights")}</h3><ul>${rights}</ul></section>`
        : ""
    }
    ${
      obligations
        ? `<section class="section obligations"><h3>${t("obligations")}</h3><ul>${obligations}</ul></section>`
        : ""
    }
    ${
      citationItems
        ? `<section class="section"><h3>${t("citations")}</h3><ul class="cite-list">${citationItems}</ul></section>`
        : ""
    }
    ${renderNationalReferences(answer)}
    ${renderClarifying(payload)}
    ${renderChips(t("followups"), answer.suggested_followups || answer.follow_up_questions || [], "followup")}
    ${
      (answer.next_steps || []).length
        ? `<section class="section"><h3>${t("nextSteps")}</h3><ul>${answer.next_steps
            .map((step) => `<li>${escapeHtml(step)}</li>`)
            .join("")}</ul></section>`
        : ""
    }
    ${answer.abstained ? "" : renderNotCovered(answer.not_covered || [])}
    ${renderTrace(payload, trace)}
    <p class="disclaimer">${escapeHtml(answer.disclaimer)} ${escapeHtml(
      answer.ai_transparency_notice,
    )}</p>
  `;

  els.result.querySelectorAll("[data-followup]").forEach((button) => {
    button.addEventListener("click", () => {
      els.question.value = button.dataset.followup;
      ask(button.dataset.followup, { keepHistory: true });
    });
  });
  els.result.querySelectorAll("[data-clarify-id]").forEach((button) => {
    button.addEventListener("click", () => {
      const id = button.dataset.clarifyId;
      const value = button.dataset.clarifyValue;
      const label = button.textContent.trim();
      state.clarifications = { ...state.clarifications, [id]: value };
      els.question.value = label;
      ask(label, { clarifications: state.clarifications, keepHistory: true });
    });
  });
  const rawToggle = els.result.querySelector("[data-raw-toggle]");
  const rawBlock = els.result.querySelector("[data-raw-json]");
  if (rawToggle && rawBlock) {
    rawToggle.addEventListener("click", () => {
      const hidden = rawBlock.hasAttribute("hidden");
      rawBlock.toggleAttribute("hidden", !hidden);
      rawToggle.textContent = hidden ? t("hideJson") : t("rawJson");
    });
  }
}

function renderNationalReferences(answer) {
  const references = answer.national_references || [];
  if (!references.length || answer.abstained) {
    return "";
  }
  const items = references
    .map((reference) => {
      const euLabel =
        (state.lang === "bg" ? reference.eu_label_bg : reference.eu_label_en) ||
        reference.eu_label_en ||
        "";
      const provision = state.lang === "bg" ? reference.provision_bg : reference.provision_en;
      const note = state.lang === "bg" ? reference.note_bg : reference.note_en;
      const authority = state.lang === "bg" ? reference.authority_bg : reference.authority_en;
      let relation = t("nationalAct");
      if (reference.relationship === "transposes_directive") {
        relation = t("transposedBy");
      } else if (reference.relationship === "supplements_regulation") {
        relation = t("directlyApplicable");
      }
      const mapping = euLabel
        ? `${escapeHtml(euLabel)} → ${escapeHtml(provision)}`
        : escapeHtml(provision);
      const host = String(reference.authority_url || "")
        .replace(/^https?:\/\//, "")
        .replace(/\/$/, "");
      const link = reference.authority_url
        ? `<a href="${escapeHtml(reference.authority_url)}" target="_blank" rel="noreferrer">${escapeHtml(
            host || reference.authority_url,
          )}</a>`
        : "";
      return `<li class="national-card">
        <div class="cite-meta">${escapeHtml(relation)}</div>
        <strong>${mapping}</strong>
        <p class="meta">${escapeHtml(note)}</p>
        <div class="national-authority">
          <strong>${t("competentAuthority")}:</strong> ${escapeHtml(authority)}
          ${link}
        </div>
      </li>`;
    })
    .join("");
  return `<section class="section national-law"><h3>${t("nationalLaw")}</h3><ul class="cite-list">${items}</ul></section>`;
}

function renderCitation(citation) {
  const paragraph = citation.paragraph ? ` (${escapeHtml(citation.paragraph)})` : "";
  const celex = citation.celex || citation.document_slug || citation.version;
  const date = citation.version_date || "";
  const quote = citation.quote
    ? `<details class="excerpt"><summary>${t("excerpt")}</summary><p>${escapeHtml(
        citation.quote,
      )}</p></details>`
    : "";
  const link = citation.official_url
    ? `<a href="${escapeHtml(citation.official_url)}" target="_blank" rel="noreferrer">${escapeHtml(
        citation.official_url,
      )}</a>`
    : "";
  return `<li class="cite-card">
    <strong>${escapeHtml(citation.act)}</strong>
    <div class="cite-meta">Art. ${escapeHtml(citation.article)}${paragraph} · ${escapeHtml(
      celex,
    )} · ${t("version")} ${escapeHtml(citation.version)}${date ? ` · ${escapeHtml(date)}` : ""}</div>
    ${link}
    ${quote}
  </li>`;
}

function renderClarifying(payload) {
  const structured = payload.clarifying || [];
  if (structured.length) {
    return `<section class="section"><h3>${t("clarifying")}</h3>${structured
      .map((item) => {
        const options = (item.options || [])
          .map((option) => {
            const mapped =
              (OPTION_VALUES[item.id] &&
                OPTION_VALUES[item.id][payload.answer.language] &&
                OPTION_VALUES[item.id][payload.answer.language][option]) ||
              option;
            return `<button type="button" class="chip" data-clarify-id="${escapeHtml(
              item.id,
            )}" data-clarify-value="${escapeHtml(mapped)}">${escapeHtml(option)}</button>`;
          })
          .join("");
        return `<p>${escapeHtml(item.question)}</p><div class="chip-row">${options}</div>`;
      })
      .join("")}</section>`;
  }
  return renderChips(t("clarifying"), payload.answer.clarifying_questions || [], "clarify-text");
}

function renderChips(title, items, kind) {
  if (!items.length) {
    return "";
  }
  const chips = items
    .map((item) => {
      if (kind === "followup") {
        return `<button type="button" class="chip" data-followup="${escapeHtml(item)}">${escapeHtml(
          item,
        )}</button>`;
      }
      return `<button type="button" class="chip" data-followup="${escapeHtml(item)}">${escapeHtml(
        item,
      )}</button>`;
    })
    .join("");
  return `<section class="section"><h3>${title}</h3><div class="chip-row">${chips}</div></section>`;
}

function renderTrace(payload, trace) {
  const latency = Object.entries(trace.latency_ms || {})
    .map(([stage, value]) => `${escapeHtml(stage)}: ${escapeHtml(String(value))}`)
    .join(" · ");
  return `<details class="section">
    <summary><strong>${t("pipeline")}</strong></summary>
    <div class="trace-grid">
      <div><strong>${t("language")}</strong><span>${escapeHtml(trace.language)}</span></div>
      <div><strong>${t("domain")}</strong><span>${escapeHtml(trace.domain)}</span></div>
      <div><strong>${t("original")}</strong><span>${escapeHtml(
        trace.original_query || payload.question,
      )}</span></div>
      <div><strong>${t("rewritten")}</strong><span>${escapeHtml(trace.rewritten_query)}</span></div>
      <div><strong>${t("mode")}</strong><span>${escapeHtml(trace.retrieval_mode)}</span></div>
      <div><strong>${t("generator")}</strong><span>${escapeHtml(trace.generator_mode)}</span></div>
      <div><strong>${t("retrieved")}</strong><span>${escapeHtml(
        String(trace.retrieved_citation_count),
      )}</span></div>
      <div><strong>${t("verified")}</strong><span>${escapeHtml(
        String(trace.verified_citation_count),
      )}</span></div>
      <div><strong>${t("numericChecked")}</strong><span>${escapeHtml(
        String(trace.numeric_claims_checked ?? 0),
      )}</span></div>
      <div><strong>${t("numericDropped")}</strong><span>${escapeHtml(
        String(trace.numeric_mismatches_dropped ?? 0),
      )}</span></div>
      <div><strong>${t("historyTurns")}</strong><span>${escapeHtml(
        String(trace.history_turns_used ?? 0),
      )}</span></div>
      <div><strong>${t("nationalRefs")}</strong><span>${escapeHtml(
        String(trace.national_reference_count ?? 0),
      )}</span></div>
      <div><strong>${t("contextualized")}</strong><span>${escapeHtml(
        trace.contextualized_query || payload.question,
      )}</span></div>
    </div>
    <p class="meta"><strong>${t("latency")}:</strong> ${latency}</p>
    <button type="button" class="ghost-btn" data-raw-toggle>${t("rawJson")}</button>
    <pre class="raw-json" data-raw-json hidden>${escapeHtml(JSON.stringify(payload, null, 2))}</pre>
  </details>`;
}

async function openSources() {
  els.sourcesDrawer.hidden = false;
  const response = await fetch("/sources");
  const payload = await response.json();
  const domains = payload.domains
    .map(
      (domain) =>
        `<li class="source-card"><strong>${escapeHtml(
          state.lang === "bg" ? domain.name_bg : domain.name_en,
        )}</strong><div class="meta">${escapeHtml(domain.id)}</div></li>`,
    )
    .join("");
  const documents = payload.documents
    .map((document) => {
      const versions = (document.versions || [])
        .map(
          (version) =>
            `${escapeHtml(version.version_label)}${
              version.valid_from ? ` · ${escapeHtml(version.valid_from)}` : ""
            }${version.in_force ? " · in force" : ""}`,
        )
        .join("<br>");
      return `<li class="source-card">
        <strong>${escapeHtml(state.lang === "bg" ? document.title_bg : document.title_en)}</strong>
        <div class="meta">${escapeHtml(document.jurisdiction)} · ${escapeHtml(
          (document.domains || []).join(", "),
        )} · ${t("languages")}: ${escapeHtml((document.languages || []).join(", "))}</div>
        <div class="meta">${versions || t("noVersion")}</div>
      </li>`;
    })
    .join("");
  els.sourcesBody.innerHTML = `
    <p class="meta">${t("verifiedAt")}: ${escapeHtml(payload.verified_at)}</p>
    <h3>${t("domains")}</h3>
    <ul class="sources-list">${domains}</ul>
    <h3>${t("documents")}</h3>
    <ul class="sources-list">${documents}</ul>
  `;
}

async function openTraces() {
  els.tracesDrawer.hidden = false;
  const response = await fetch("/traces");
  const payload = await response.json();
  if (!payload.traces.length) {
    els.tracesBody.innerHTML = `<p>${t("emptyTraces")}</p>`;
    return;
  }
  els.tracesBody.innerHTML = `<ul class="trace-list">${payload.traces
    .map(
      (trace) => `<li class="trace-card">
        <strong>${escapeHtml(trace.question_preview)}</strong>
        <div class="meta">${escapeHtml(trace.language)} · ${escapeHtml(trace.domain)} · ${escapeHtml(
          trace.retrieval_mode,
        )}</div>
        <div class="meta">${t("rewritten")}: ${escapeHtml(trace.rewritten_query_preview)}</div>
        <div class="meta">${t("retrieved")}: ${trace.retrieved_citation_count} · ${t(
          "verified",
        )}: ${trace.verified_citation_count}</div>
        <div class="meta">${t("latency")}: ${escapeHtml(
          String((trace.latency_ms && trace.latency_ms.total) || ""),
        )}</div>
      </li>`,
    )
    .join("")}</ul>`;
}

function humanizeDomain(domain) {
  if (domain === "out_of_scope") {
    return t("domainOutOfScope");
  }
  return domain || "";
}

function humanizeReason(reason) {
  if (reason === "out_of_scope" || reason === "matched_out_of_scope_terms") {
    return t("reasonOutOfScope");
  }
  if (reason === "no_retrieval_hits") {
    return t("reasonNoHits");
  }
  if (reason === "no_verified_citations" || reason === "no_extractable_claims") {
    return t("reasonNoCitations");
  }
  if (reason === "unsupported_numeric_claims") {
    return t("reasonNumeric");
  }
  return reason || "";
}

function renderNotCovered(items) {
  const visible = items
    .map((item) => humanizeReason(item) || item)
    .filter((item) => item && !/^[a-z0-9_]+$/.test(item));
  if (!visible.length) {
    return "";
  }
  return `<section class="section"><h3>${t("notCovered")}</h3><ul>${visible
    .map((item) => `<li>${escapeHtml(item)}</li>`)
    .join("")}</ul></section>`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

document.querySelectorAll(".lang-btn").forEach((button) => {
  button.addEventListener("click", () => applyLanguage(button.dataset.lang));
});
els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(els.question.value, { keepHistory: true });
});
els.resetConversation.addEventListener("click", resetConversation);
document.getElementById("open-sources").addEventListener("click", openSources);
document.getElementById("close-sources").addEventListener("click", () => {
  els.sourcesDrawer.hidden = true;
});
document.getElementById("open-traces").addEventListener("click", openTraces);
document.getElementById("close-traces").addEventListener("click", () => {
  els.tracesDrawer.hidden = true;
});
els.sourcesDrawer.addEventListener("click", (event) => {
  if (event.target === els.sourcesDrawer) {
    els.sourcesDrawer.hidden = true;
  }
});
els.tracesDrawer.addEventListener("click", (event) => {
  if (event.target === els.tracesDrawer) {
    els.tracesDrawer.hidden = true;
  }
});

applyLanguage("bg");
