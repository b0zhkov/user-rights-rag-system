# Rights & Obligations of Bulgarian and EU Citizens

[![CI](https://github.com/b0zhkov/user-rights-rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/b0zhkov/user-rights-rag-system/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A bilingual (Bulgarian + English) retrieval-augmented assistant for everyday legal questions. Ask in ordinary language — “My washing machine broke after 14 months, what can I do?” — and the system returns **rights**, **obligations and deadlines**, **verified citations** (act, article, paragraph/алинея, version), next steps, and an explicit abstention when the loaded texts are not enough.

This repository is a portfolio demo of a production-shaped legal RAG pipeline: official-source ingestion, structure-aware retrieval, grounded generation with citation checks, a bilingual UI, privacy-safe traces, and a version-freshness helper.

The original Bulgarian design document, including the 26 December 2026 source verification log, is in [`docs/plan-bg-eu-prava-rag.md`](docs/plan-bg-eu-prava-rag.md).

## The problem

People ask legal questions the way they speak. Statutes do not. A short prompt such as “they refused my return” or “my boss will not pay my leave” hides facts that change the answer: online vs in-store purchase, time elapsed, contract type, whether a flight was inside the EU.

Generic chatbots also tend to list rights and skip the other half of the rule: **what the person must do, by when, and what happens if they miss the deadline**. For consumer withdrawal, air-passenger claims, GDPR requests, and labour notice periods, those deadlines *are* the product.

This project treats that gap as a first-class requirement:

| Block | Contents |
| --- | --- |
| Short answer | Two or three plain-language sentences. |
| Your rights | Each right tied to a citation. |
| Your obligations and deadlines | What the user must do, the time limit, and the consequence of missing it. |
| Next steps | Trader, KZP, CPDP, labour inspectorate, or aviation authority, in order. |
| Exact texts | Verbatim provisions with official URL and version/date. |
| Not covered | Missing facts, plus a standing notice that this is not legal advice. |

If retrieval, reranking, or citation checks cannot support the claim, the system abstains and points to the competent authority.

The demo UI also shows a standing **EU AI Act Article 50** notice (you are talking to an AI system) and a **GDPR** reminder not to enter personal data.

## Demo screenshots

The zero-key local demo (`rights-rag serve`) renders structured bilingual answers, a short conversation thread, and privacy-safe pipeline metadata.

![Bulgarian grounded answer for an online 14-day withdrawal, with rights, obligations, verified citations, and the Bulgarian law and competent-authority panel](docs/images/demo-bg-answer.png)

*Bulgarian grounded answer: short answer, rights, obligations and deadlines, verified citations, and the **Българско законодателство и компетентен орган** panel.*

![English multi-turn conversation in which a clarifying question is resolved by a follow-up answer](docs/images/demo-en-multiturn.png)

*English multi-turn thread: “Can I return the goods?” asks for the purchase channel, then “I bought it online 10 days ago.” produces a grounded withdrawal answer.*

![Pipeline trace inspector with per-stage latency and the Sources and Versions drawer showing verified act versions](docs/images/demo-trace-inspector.png)

*Pipeline trace inspector and Sources & Versions drawer: privacy-safe stage timings, citation counts, and the official act versions used by the demo.*

## Architecture

```mermaid
flowchart TD
  subgraph offline [Offline indexing]
    sources[CELLAR REST / official BG files]
    snap[Snapshot + SHA-256 + version date]
    parse[Formex / XHTML / PDF / DOCX parsers]
    chunk[Structure-aware parent-child chunks]
    store[(PostgreSQL 16 + pgvector + FTS)]
    sources --> snap --> parse --> chunk --> store
  end

  subgraph online [Online answer]
    ui[Bilingual demo UI at /]
    ask[POST /ask]
    qp[Language, domain, rewrite, clarification]
    hyb[Hybrid BM25 + dense + RRF]
    rr[Reranker + parent expansion]
    gen[LLM or extractive generator]
    ver[Citation verifier / abstention]
    traces[GET /traces ring buffer]
    ui --> ask --> qp --> hyb --> rr --> gen --> ver --> ui
    ask --> traces
  end

  store -.-> hyb
  cellar[CELLAR SPARQL] --> freshness[rights-rag check-updates]
```

Without Postgres or model weights, the API loads the bundled excerpt corpus in `eval/corpus/` and uses deterministic hash embeddings plus a lexical reranker. That is enough for the zero-key demo.

## Engineering decisions and trade-offs

**PostgreSQL + pgvector, not a standalone vector database.** Versions, citations, filters, vectors, and lexical search live in one store. The MVP corpus is thousands of provisions, not web-scale. Qdrant would be stronger for large multi-tenant search, but it would add a second system for metadata and versioning.

**Structure-aware parent-child chunking.** Retrieval matches an алинея or paragraph; generation answers from the parent article so conditions and exceptions in neighbouring paragraphs are not dropped. Length-based chunks would split those conditions across windows and make citation IDs unstable.

**Hybrid BM25 + dense retrieval + reranker.** Lexical search catches article numbers and statutory terms. Dense search bridges colloquial questions and legal phrasing, including BG/EN. Weighted Reciprocal Rank Fusion slightly prefers dense ranks, then the reranker blends a normalized fusion prior with stemmed coverage, phrase overlap, and article-number matches so a noisy overlap score cannot discard a strong dense hit.

**Strict post-generation citation verification.** Every citation is checked for act, article, paragraph, and quote overlap against the retrieved parent provisions. Fabricated citations are removed. If none remain, or the question is out of scope, the system abstains. A fluent answer without a verified citation is rejected by the schema.

**Claim-level numeric checks.** After citation matching, rights and obligations are scanned for durations, money amounts, and distances in Bulgarian and English (`14 дни` / `14 days`, `250 евро` / `EUR 250`, `1500 км` / `1500 kilometres`). A claim must appear in a cited or retrieved parent provision. Unsupported numbers are dropped; if nothing grounded remains, the system abstains.

**EU ↔ Bulgarian transposition and enforcement mapping.** Directives do not apply directly between private parties in Bulgaria, and even directly applicable regulations are enforced by named national authorities. After citation verification, a grounded answer attaches only curated cross-references from `data/cross_references.json`: the transposing or supplementary Bulgarian provision, and the competent authority (`kzp.bg`, `cpdp.bg`, `caa.bg`, `gli.government.bg`). The registry is offline and deterministic. Bulgarian article numbers are never inferred; they appear only when the verified EU or national citation is in that registry. Abstentions and clarifying questions carry no national references.

**Multi-turn follow-ups.** `POST /ask` accepts a bounded `conversation_history`. Short clarifications such as “I bought it online 10 days ago” are merged with the prior user question before classification and retrieval, so the same clarifying question is not asked again. `GET /traces` stores only the turn count, never the history text.

**Extractive fallback when no LLM key is set.** `LLM_API_BASE`, `LLM_API_KEY`, and `LLM_MODEL` enable any OpenAI-compatible chat API. Empty values keep CI and the public demo offline and deterministic.

**CELLAR, not EUR-Lex HTML scraping.** Consolidated EUR-Lex pages returned a bot challenge during the 26 December 2026 check. CELLAR served BG/EN Formex and XHTML without registration.

## MVP scope

Four domains with frequent questions and inspectable official texts:

1. **Consumer rights and complaints** — Directive 2011/83/EU (consolidated 27.09.2026), Directive (EU) 2019/771 (consolidated 31.07.2026), Bulgarian Consumer Protection Act, and the digital-content / sale-of-goods act.
2. **Air passenger rights** — Regulation (EC) No 261/2004, currently applicable consolidated version `02004R0261-20050217`. Regulation (EU) **2026/2202** amends 261/2004 and applies from **23 October 2027**; the future consolidated version is stored and flagged, not treated as in force.
3. **Personal data** — GDPR (`32016R0679`, consolidated `02016R0679-20160504`) and the Bulgarian Personal Data Protection Act.
4. **Basic labour rights** — Bulgarian Labour Code, preferring the IISDA consolidated PDF.

Out of MVP: case law, the full Bulgarian statute book, complaint drafting, and personalised legal advice.

## EU ↔ Bulgarian transposition and enforcement

EU directives in this corpus are enforced in Bulgaria through national statutes. Directly applicable regulations still have a Bulgarian complaint and supervision path. The demo therefore shows a **Bulgarian Law & Enforcement Authority** panel under the verified citations.

| EU / national act | Bulgarian mapping | Competent authority |
| --- | --- | --- |
| Directive 2011/83/EU, Arts. 9, 11, 13, 14 | ЗЗП, чл. 50, 52, 54, 55 | КЗП (`kzp.bg`) |
| Directive (EU) 2019/771, Arts. 10, 11, 13 | ЗПЦСЦУПС, чл. 31, 32, 33–36 | КЗП (`kzp.bg`) |
| GDPR, Arts. 12, 15, 17, 20, 77 | Directly applicable; complaint path ЗЗЛД, чл. 38 | КЗЛД (`cpdp.bg`) |
| Regulation (EC) No 261/2004, Arts. 5–9 | Directly applicable; enforcement under ЗГВ | ГД ГВА (`caa.bg`) |
| Labour Code | National act itself | ИА ГИТ (`gli.government.bg`) |

The mapping lives in [`data/cross_references.json`](data/cross_references.json) and is loaded by `rights_rag.legal.cross_references`. It is curated and offline. The system does not scrape `lex.bg`, and it never invents a Bulgarian article number that is absent from the registry.

## One-command local demo

Requirements: Python 3.11+. No API keys and no Postgres are required for the interactive demo.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
rights-rag serve
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). The same app starts with:

```bash
uvicorn rights_rag.api.app:app --host 0.0.0.0 --port 8000
```

Or with Docker Compose, which also starts Postgres/pgvector:

```bash
docker compose up --build
```

The UI is bilingual, ships six curated sample questions, renders structured answer cards, keeps a short conversation thread with a **New conversation / Нов разговор** reset, and exposes a Sources & Versions drawer plus a pipeline-trace inspector. `GET /traces` returns the last 50 anonymized request traces.

Useful endpoints:

- `GET /` — interactive demo
- `GET /health`
- `GET /sources`
- `GET /traces`
- `POST /search`
- `POST /ask`

Check whether CELLAR has newer consolidated EU versions than `data/sources/sources.yml`:

```bash
rights-rag check-updates --offline
# live SPARQL:
rights-rag check-updates
```

## Full local setup with Postgres

```bash
cp .env.example .env
docker compose up -d db
alembic upgrade head
rights-rag serve
```

Ingest official texts after the schema is applied:

```bash
rights-rag ingest --dry-run --jsonl /tmp/rights-rag.jsonl --scope eu
rights-rag ingest --scope eu

mkdir -p data/raw/bg/bg-labour-code
# copy the IISDA Labour Code PDF into that directory, then:
rights-rag ingest --scope bg --bg-file bg-labour-code=data/raw/bg/bg-labour-code/labour-code.pdf
```

CELLAR snapshots are cached under `data/raw/cellar/{celex}/{lang}/` with SHA-256 metadata. Do not scrape `lex.bg` or `eur-lex.europa.eu`.

Index and search without model weights:

```bash
rights-rag ingest --dry-run --jsonl /tmp/rights-rag.jsonl --scope bg \
  --bg-file bg-labour-code=tests/fixtures/bg/labour_code_excerpt.txt
rights-rag index --jsonl /tmp/rights-rag.jsonl --output /tmp/chunks.json
rights-rag search "Колко дни платен годишен отпуск имам?" --index /tmp/chunks.json
rights-rag ask "Искам да ми изтрият личните данни." --extractive
```

Real `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` weights are optional: `pip install -e ".[retrieval]"` and set `ALLOW_REAL_MODELS=true`. Never commit real API keys.

## Public Demo Deployment

The Docker image starts the zero-key offline demo, runs as a non-root user, honours `PORT`, and exposes `GET /health`. Step-by-step instructions for Render, Fly.io, Hugging Face Spaces, and local Compose are in [`docs/deployment.md`](docs/deployment.md). Ready-to-use manifests:

- [`render.yaml`](render.yaml) — Render Web Service blueprint
- [`fly.toml`](fly.toml) — Fly.io app config with auto stop/start
- [`deploy/hf-space/README.md`](deploy/hf-space/README.md) — Hugging Face Docker Space metadata (`app_port: 7860`)

No paid API keys are required. Set `LLM_API_KEY` and `DATABASE_URL` only when you want live generation or pgvector.

## Benchmarks

Offline retrieval evaluation (`python eval/retrieval.py`) on the 106-question golden set (53 BG / 53 EN) and excerpt corpus:

| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25_only | 0.464 | 0.709 | 0.792 | 0.821 | 0.693 | 0.764 |
| dense_only | 0.436 | 0.781 | 0.910 | 0.997 | 0.716 | 0.841 |
| hybrid_rrf | 0.459 | 0.772 | 0.915 | 0.997 | 0.728 | 0.861 |
| hybrid_rrf_rerank | 0.525 | 0.832 | 0.934 | 1.000 | 0.775 | 0.894 |

Language breakdown for the default `hybrid_rrf_rerank` mode:

| Language | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BG | 0.516 | 0.877 | 0.943 | 1.000 | 0.780 | 0.891 |
| EN | 0.535 | 0.786 | 0.925 | 1.000 | 0.771 | 0.896 |

These numbers use the offline hash embeddings and lexical reranker, not the full bge-m3 models. Hybrid RRF + rerank is the highest or tied-highest mode on Recall@1, Recall@3, Recall@5, MRR, and nDCG@5.

Offline generation evaluation (`python eval/generation.py`) on the 42-case Phase 5 set:

| Metric | Result |
| --- | ---: |
| Citation precision | 1.000 |
| Fabricated citations | 0 |
| Abstention accuracy | 1.000 |
| Obligations/deadlines presence | 1.000 |
| Clarification accuracy | 1.000 |
| Expected-article hit rate | 1.000 |
| Numeric mismatches slipped | 0 |

These generation numbers use the deterministic extractive fallback, not a live LLM. The set includes bilingual answers, out-of-scope abstentions, clarifying questions, multi-turn `conversation_history` follow-ups, prompt-injection and fabricated-article traps, and synthetic numeric-hallucination verifier checks.

### Offline latency, memory, and cost baseline

Measured with `python eval/benchmark_live.py --profile offline --json-out eval/reports/offline_baseline.json --md-out eval/reports/offline_baseline.md` on the fixture corpus (106 retrieval questions, 42 generation cases). Full artifact: [`eval/reports/offline_baseline.md`](eval/reports/offline_baseline.md).

| Metric | Offline measured result |
| --- | ---: |
| Index build time (ms) | 29.116 |
| Retrieval p50 (ms) | 3.409 |
| Retrieval p95 (ms) | 4.633 |
| End-to-end `/ask` p50 (ms) | 6.437 |
| End-to-end `/ask` p95 (ms) | 9.257 |
| Peak RSS memory (MB) | 49.871 |
| Estimated USD / 1,000 queries | 0.0000 |

These latency and memory numbers come from the deterministic hash embedder, lexical reranker, and extractive generator used by CI. Measure `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, and live-LLM latency on local hardware:

```bash
pip install -e ".[retrieval]"
rights-rag benchmark --profile neural --json-out eval/reports/neural.json --md-out eval/reports/neural.md
# live OpenAI-compatible LLM, after setting OPENAI_API_KEY or LLM_API_KEY:
rights-rag benchmark --profile full --input-price-per-1m 0.15 --output-price-per-1m 0.60
```

`--corpus-mode processed` uses ingested CELLAR + IISDA JSONL under `data/processed/` when those files exist. `--profile neural` fails with an install hint if the optional retrieval extra is missing.

CI fails the pull request when retrieval or generation metrics fall through the regression gates:

```bash
python eval/retrieval.py --min-recall-at-10 0.95 --min-mrr 0.70 --min-ndcg-at-5 0.80
python eval/generation.py --min-citation-precision 1.0 --max-fabricated-citations 0 \
  --min-abstention-accuracy 1.0 --min-obligations-presence 1.0 --min-clarification-accuracy 1.0
```

Run the same checks CI runs:

```bash
ruff check .
ruff format --check .
pytest
python eval/retrieval.py --min-recall-at-10 0.95 --min-mrr 0.70 --min-ndcg-at-5 0.80
python eval/generation.py --min-citation-precision 1.0 --max-fabricated-citations 0 \
  --min-abstention-accuracy 1.0 --min-obligations-presence 1.0 --min-clarification-accuracy 1.0
python eval/benchmark_live.py --profile offline
rights-rag check-updates --offline
```

Live PostgreSQL 16 + `pgvector` checks run only when `DATABASE_URL` is set. Offline `pytest` skips them:

```bash
docker compose up -d db
export DATABASE_URL=postgresql+psycopg://rights:change-me@localhost:5432/rights_rag
alembic upgrade head
pytest -m postgres
```

## What didn't work / real-world challenges

**EUR-Lex WAF challenge.** On 26 December 2026, consolidated EUR-Lex HTML URLs returned HTTP 202 with an empty body and `x-amzn-waf-action: challenge`. The ingestion path therefore uses the Publications Office CELLAR REST API, with Formex → XHTML → HTML fallback.

**lex.bg robots.txt.** lex.bg is convenient for manual parser checks, but `robots.txt` disallows generic robots and the site terms restrict reuse. Bulgarian acts are loaded from official files such as the IISDA Labour Code PDF. Automated lex.bg scraping is forbidden in the source registry.

**Bulgarian stemming.** PostgreSQL full-text search has no built-in Snowball stemmer for Bulgarian. The offline demo uses an in-process Bulgarian stemmer plus BM25; Postgres FTS stays on the `simple` configuration until a measured Ispell/BulStem setup is justified.

**Missing CELLAR language streams.** Some older consolidated English versions returned 404 for XHTML. The client retries HTML and records the fallback.

**Stale official copies.** The GLI Labour Code PDF lagged the IISDA copy during the source check. Version dates are stored and shown so answers can cite the text they actually used.

**Colloquial questions hide decisive facts.** “Can I return the goods?” needs a purchase-channel clarification. The UI turns those clarifying questions into clickable chips and sends the prior turns as `conversation_history`, instead of concatenating chip text onto a single stateless query.

## Repository layout

```text
src/rights_rag/          Application package
  api/                   FastAPI app, JSON routes, demo homepage
  web/static/            Vanilla HTML/CSS/JS bilingual UI
  db/                    SQLAlchemy models for the core schema
  ingestion/             CELLAR client, EU/BG parsers, loader, freshness check
  retrieval/             Chunker, BM25/FTS, embeddings, hybrid RRF, reranker
  qa/                    Query pipeline, numeric claim checks, generator, citation verifier
  legal/                 Curated EU ↔ Bulgarian cross-reference registry and loader
  observability/         Privacy-safe in-memory trace store
  schemas/               Pydantic contracts, including the structured answer
  sources/               YAML registry loader
data/sources/            Codified MVP domains, verified sources, CELLAR snapshot
data/cross_references.json  Verified EU article ↔ Bulgarian statute and authority mapping
eval/                    Golden retrieval/generation questions, offline corpus, live benchmark
docs/deployment.md       Render, Fly.io, Hugging Face Spaces, and Compose instructions
docs/images/             Bilingual demo UI screenshots
tests/                   Offline unit tests, parser fixtures, and optional pgvector integration tests
```

## Answer contract

`/ask` responses use `StructuredAnswer`:

- `rights` and `obligations_and_deadlines`, each with citations
- `citations[]` with act, CELEX or law key, article, paragraph, version, version date, canonical URL, and a verbatim quote
- `national_references[]` with the verified Bulgarian transposition or enforcement act, provision, and competent authority
- `clarifying_questions` when a critical fact is missing
- `suggested_followups` with two or three next questions
- `abstained` / `insufficient_basis` plus `abstention_reason`
- language-specific informational `disclaimer` and AI Act Article 50 notice

A grounded answer without citations is rejected by the schema. An abstention cannot assert rights.

## Roadmap

| Phase | Outcome |
| --- | --- |
| **0 — Foundation** | Repo layout, Dockerized Postgres/pgvector, schema, source registry, API contracts, CI |
| **1 — Data** | CELLAR Formex/XHTML ingest, BG PDF/DOCX parsers, versions and references |
| **2 — Retrieval** | Structure-aware chunks, bge-m3 embeddings, hybrid + RRF, reranker, first golden set |
| **3 — Answers** | Query pipeline, structured generation, citation checks, abstention |
| **4 — UI and tracing** | Bilingual interface, citation display, pipeline traces, version refresh |
| **5 — Evaluation** | 100–150 question golden set, published metrics, CI regression gates |
| **Hardening step 1** | Claim-level numeric/deadline checks and multi-turn conversation context |
| **Hardening step 2** | Retrieval tuning, 100+ BG/EN golden eval, adversarial cases, CI regression gates |
| **Hardening step 3** | EU ↔ Bulgarian transposition mapping, national citations, and enforcement authorities |
| **Hardening step 4** | Real-model benchmark harness with latency/cost telemetry, plus public demo deployment packaging |

## Legal notice

This software provides general legal information from cited official texts. It is not a lawyer and not a substitute for advice on a specific case. Do not enter personal data in the demo. Statutory texts are used under the public-law publication rules described in the design document; private database terms still apply to sites such as lex.bg.

## License

MIT. See [`LICENSE`](LICENSE).
