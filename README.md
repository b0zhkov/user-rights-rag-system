# Rights & Obligations of Bulgarian and EU Citizens

A bilingual (Bulgarian + English) retrieval-augmented assistant for everyday legal questions. A user can ask in ordinary language — “My washing machine broke after 14 months, what can I do?” — and the system is designed to return **rights**, **obligations and deadlines**, **verified citations** (act, article, paragraph/алинея, version), next steps, and an explicit abstention when the loaded texts are not enough.

This repository currently contains **Phase 3 (Answers)**: everyday-query analysis, grounded structured generation, citation verification, abstention, `POST /ask`, and an offline generation eval harness. Retrieval from Phase 2 remains available through `POST /search`.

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

## Architecture

```text
OFFLINE: INDEXING
  CELLAR (EU) / official BG files
           │
           ▼
  snapshot + checksum + version/date
           │
           ▼
  parsers (Formex XML / XHTML / PDF / DOCX)
           │
           ▼
  structure-aware chunks  (chapter → article → paragraph/алинея)
           │
           ▼
  PostgreSQL 16
    documents · document_versions · provisions
    provision_references · eu_bg_mappings
    chunks (bge-m3 1024-d vectors + FTS metadata)

ONLINE: ANSWER
  question (BG/EN)
      → language, domain, rewrite, missing-fact check
      → hybrid retrieval (lexical + dense) → RRF → reranker
      → parent article + one-hop references
      → structured JSON answer
      → citation existence / support / number checks
      → abstain or return rights + obligations + deadlines + disclaimer
```

Phase 3 analyses an everyday question (language, domain, rewrite, clarifying questions), retrieves parent provisions, generates a structured answer, verifies every citation against the retrieved context, and abstains when the texts cannot support a claim. Without `LLM_API_KEY`, generation uses a deterministic extractive fallback so CI and local demos work offline.

### Why this stack

- **PostgreSQL + pgvector + FTS** keeps versions, citations, filters, vectors, and lexical search in one store. The MVP corpus is thousands of provisions, not web-scale.
- **Structure-aware chunking** retrieves an алинея or paragraph, then answers from the parent article so conditions and exceptions are not dropped.
- **CELLAR REST**, not EUR-Lex HTML scraping. On 26 December 2026, consolidated EUR-Lex pages returned a bot challenge; CELLAR served BG/EN Formex and XHTML without registration.
- **No automated lex.bg scraping.** `robots.txt` disallows generic robots, and the site terms restrict reuse. lex.bg is registered for manual parser checks only.

## MVP scope

Four domains with frequent questions and inspectable official texts:

1. **Consumer rights and complaints** — Directive 2011/83/EU (consolidated 27.09.2026), Directive (EU) 2019/771 (consolidated 31.07.2026), Bulgarian Consumer Protection Act, and the digital-content / sale-of-goods act.
2. **Air passenger rights** — Regulation (EC) No 261/2004, currently applicable consolidated version `02004R0261-20050217`. Regulation (EU) **2026/2202** amends 261/2004 and applies from **23 October 2027**; the future consolidated version is stored and flagged, not treated as in force.
3. **Personal data** — GDPR (`32016R0679`, consolidated `02016R0679-20160504`) and the Bulgarian Personal Data Protection Act.
4. **Basic labour rights** — Bulgarian Labour Code, preferring the IISDA consolidated PDF.

Out of MVP: case law, the full Bulgarian statute book, complaint drafting, and personalised legal advice.

EU regulations are cited directly. EU directives are usually answered from the Bulgarian transposing provision, with the directive article as context. That relationship is modelled later in `eu_bg_mappings`.

## Repository layout

```text
src/rights_rag/          Application package
  api/                   FastAPI app (`GET /health`, `GET /sources`, `POST /search`, `POST /ask`)
  db/                    SQLAlchemy models for the core schema
  ingestion/             CELLAR client, EU/BG parsers, loader
  retrieval/             Chunker, BM25/FTS, embeddings, hybrid RRF, reranker
  qa/                    Query pipeline, grounded generator, citation verifier
  schemas/               Pydantic contracts, including the structured answer
  sources/               YAML registry loader
data/sources/sources.yml Codified MVP domains and verified sources
data/raw/                Local snapshots only (gitignored)
alembic/                 Schema migrations
docs/                    Design plan
eval/                    Golden retrieval/generation questions, offline corpus, metrics harnesses
tests/                   Offline unit tests and parser fixtures
```

## Quickstart

Requirements: Python 3.11+, Docker Compose.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

docker compose up -d db
# after the database is healthy:
alembic upgrade head

uvicorn rights_rag.api.app:app --reload
# or: rights-rag serve
```

Then open:

- `GET http://127.0.0.1:8000/health`
- `GET http://127.0.0.1:8000/sources`
- `POST http://127.0.0.1:8000/search`
- `POST http://127.0.0.1:8000/ask`

Ingest official texts after the schema is applied:

```bash
# Inspect parsing without PostgreSQL
rights-rag ingest --dry-run --jsonl /tmp/rights-rag.jsonl --scope eu

# Load into Postgres
rights-rag ingest --scope eu

# Bulgarian acts are parsed from local official files only
mkdir -p data/raw/bg/bg-labour-code
# copy the IISDA Labour Code PDF into that directory, then:
rights-rag ingest --scope bg --bg-file bg-labour-code=data/raw/bg/bg-labour-code/labour-code.pdf
```

CELLAR snapshots are cached under `data/raw/cellar/{celex}/{lang}/` with SHA-256 metadata. Re-running ingest is idempotent when the hash is unchanged. Do not scrape `lex.bg` or `eur-lex.europa.eu`.

Index and search without model weights (CI and CPU demos use the deterministic hash encoder and lexical reranker):

```bash
rights-rag ingest --dry-run --jsonl /tmp/rights-rag.jsonl --scope bg \
  --bg-file bg-labour-code=tests/fixtures/bg/labour_code_excerpt.txt
rights-rag index --jsonl /tmp/rights-rag.jsonl --output /tmp/chunks.json
rights-rag search "Колко дни платен годишен отпуск имам?" --index /tmp/chunks.json

# Compare retrieval modes on the 50-question golden set
python eval/retrieval.py

# Ask a grounded question without an LLM key (extractive fallback)
rights-rag ask "Искам да ми изтрият личните данни." --extractive
python eval/generation.py
```

`POST /search` accepts `query`, optional `language`, `domain`, `as_of`, `mode` (`bm25_only`, `dense_only`, `hybrid_rrf`, `hybrid_rrf_rerank`), and `top_k`. Without a saved index the API searches the offline eval corpus. Real `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` weights are optional: `pip install -e ".[retrieval]"` and set `ALLOW_REAL_MODELS=true`.

`POST /ask` accepts `question`, optional `language`, `domain`, `clarifications`, `mode`, and `top_k`. The response contains the verified `StructuredAnswer` plus a step trace (`rewritten_query`, retrieval mode, per-stage latency, retrieved vs verified citation counts). Set `LLM_API_BASE`, `LLM_API_KEY`, and `LLM_MODEL` to use any OpenAI-compatible chat API; otherwise `/ask` stays in extractive mode. Never commit real API keys.

Offline evaluation on the excerpt corpus currently reports:

| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25_only | 0.420 | 0.630 | 0.690 | 0.740 | 0.623 | 0.688 |
| dense_only | 0.450 | 0.720 | 0.870 | 0.993 | 0.698 | 0.840 |
| hybrid_rrf | 0.460 | 0.700 | 0.870 | 0.993 | 0.702 | 0.843 |
| hybrid_rrf_rerank | 0.490 | 0.690 | 0.840 | 0.993 | 0.728 | 0.835 |

These numbers use the offline hash embeddings and lexical reranker, not the full bge-m3 models. Hybrid RRF + rerank currently gives the best Recall@1 and MRR on this set.

Offline generation evaluation (`python eval/generation.py`) on the 18-question Phase 3 set currently reports:

| Metric | Result |
| --- | ---: |
| Citation precision | 1.000 |
| Fabricated citations | 0 |
| Abstention accuracy | 1.000 |
| Obligations/deadlines presence | 1.000 |
| Clarification accuracy | 1.000 |

These generation numbers use the deterministic extractive fallback, not a live LLM.

Run the same checks CI runs:

```bash
ruff check .
ruff format --check .
pytest
```

`docker compose up` also builds the API image. Copy `.env.example` to `.env` before using non-default database credentials. Never commit `.env`, model weights, or raw downloaded acts.

## Answer contract

`/ask` responses use `StructuredAnswer`:

- `rights` (Вашите права / Your rights) and `obligations_and_deadlines` (Вашите задължения и срокове / Your obligations and deadlines), each with citations
- `citations[]` with `act`, CELEX or law key, `article`, `paragraph`, `version`, `version_date`, canonical URL, and a verbatim quote
- `clarifying_questions` when a critical fact is missing
- `suggested_followups` with two or three next questions
- `abstained` / `insufficient_basis` plus `abstention_reason`
- language-specific informational `disclaimer` and AI Act Article 50 notice

A grounded answer without citations is rejected by the schema. An abstention cannot assert rights. After generation, every citation is checked against the retrieved parent provisions; fabricated citations are removed and the system abstains if none remain.

## Roadmap

| Phase | Outcome |
| --- | --- |
| **0 — Foundation** | Repo layout, Dockerized Postgres/pgvector, schema, source registry, API contracts, CI |
| **1 — Data** | CELLAR Formex/XHTML ingest, BG PDF/DOCX parsers, versions and references |
| **2 — Retrieval** | Structure-aware chunks, bge-m3 embeddings, hybrid + RRF, reranker, first golden set |
| **3 — Answers** (this change) | Query pipeline, structured generation, citation checks, abstention |
| **4 — UI and tracing** | Bilingual interface, citation display, Langfuse/OpenTelemetry, version refresh |
| **5 — Evaluation** | 100–150 question golden set, published metrics, CI regression gates |

## Legal notice

This software provides general legal information from cited official texts. It is not a lawyer and not a substitute for advice on a specific case. Statutory texts are used under the public-law publication rules described in the design document; private database terms still apply to sites such as lex.bg.

## License

MIT. See repository metadata in `pyproject.toml`.
