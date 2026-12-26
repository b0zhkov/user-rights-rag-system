---
title: Rights RAG
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Bilingual BG/EN assistant for Bulgarian and EU citizen rights
---

# Rights & Obligations of Bulgarian and EU Citizens

This Space runs the zero-key offline demo from
[b0zhkov/user-rights-rag-system](https://github.com/b0zhkov/user-rights-rag-system).
No API keys and no Postgres are required. The container listens on port **7860**.

## Create the Space

1. Create a new Hugging Face Space with **Docker** as the SDK.
2. Copy this file to the Space root as `README.md` so the metadata header above is detected.
3. Copy the GitHub repository contents into the Space, including `Dockerfile`, `src/`, `data/`, `eval/corpus/`, and `deploy/docker-entrypoint.sh`.
4. Set a Space variable `PORT=7860` if the runtime does not already inject it. The image health check and entrypoint both honour `PORT`.
5. Wait for the build. Open the Space URL; `GET /health` should return `{"status":"ok",...}`.

The default image uses deterministic hash embeddings, a lexical reranker, and the extractive generator. That is enough for a public demo without paid keys.

## Optional upgrades

- Live LLM: set Space secrets `LLM_API_KEY`, `LLM_API_BASE`, and `LLM_MODEL` (OpenAI-compatible).
- Postgres/pgvector: set `DATABASE_URL` to a reachable database. The demo still answers from the bundled excerpt corpus if the database is empty or unavailable.

Do not paste secrets into this README. See `docs/deployment.md` in the GitHub repository for Render, Fly.io, and Docker Compose.
