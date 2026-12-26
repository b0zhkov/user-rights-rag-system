# Public demo deployment

The default container starts the bilingual demo with **no API keys and no Postgres**. It serves the bundled excerpt corpus, hash embeddings, lexical reranking, and the extractive generator. Set `LLM_API_KEY` / `LLM_API_BASE` / `LLM_MODEL` to enable a live OpenAI-compatible model, and `DATABASE_URL` to use PostgreSQL + pgvector.

The process honours `PORT` (then `API_PORT`, then `8000`). Health checks use `GET /health`.

## Docker Compose (local)

```bash
docker compose up --build
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Compose also starts Postgres/pgvector. The API still answers if the database is empty; ingest is optional.

To run only the API image:

```bash
docker build -t rights-rag .
docker run --rm -p 8000:8000 rights-rag
```

## Render

1. Push this repository to GitHub.
2. In Render, create a **Web Service** from the repo, or apply the blueprint in [`render.yaml`](../render.yaml).
3. Runtime: Docker. Health check path: `/health`. Plan: Free is enough for the offline demo.
4. Leave `LLM_API_KEY` and `DATABASE_URL` empty for the zero-key demo. Render injects `PORT`; the entrypoint binds to it.
5. After the first deploy, put the `onrender.com` URL in the GitHub README and CV.

Optional later:

- `LLM_API_KEY`, `LLM_API_BASE`, `LLM_MODEL` for live generation
- `DATABASE_URL` for a Render Postgres instance with pgvector

## Fly.io

Install [`flyctl`](https://fly.io/docs/hands-on/install-flyctl/), then from the repository root:

```bash
fly auth login
fly launch --copy-config --yes
fly deploy
```

[`fly.toml`](../fly.toml) sets `PORT=8000`, an HTTP check on `/health`, `auto_stop_machines = "stop"`, and `auto_start_machines = true`. Change `app` if the name is taken.

Optional secrets:

```bash
fly secrets set LLM_API_KEY=... LLM_API_BASE=https://api.openai.com/v1 LLM_MODEL=gpt-4o-mini
fly secrets set DATABASE_URL=postgresql+psycopg://...
```

## Hugging Face Spaces

1. Create a Docker Space.
2. Use [`deploy/hf-space/README.md`](../deploy/hf-space/README.md) as the Space `README.md`. The YAML header sets `sdk: docker` and `app_port: 7860`.
3. Push the application files, including the root `Dockerfile`.
4. Set Space variable `PORT=7860` if needed. The entrypoint and `HEALTHCHECK` read `PORT`.
5. The Space URL is the public demo link.

The Space does not need secrets for the offline demo.

## Optional live LLM and pgvector

| Variable | Purpose |
| --- | --- |
| `LLM_API_KEY` | OpenAI-compatible API key. Empty keeps extractive answers. |
| `LLM_API_BASE` | Chat Completions base URL, for example `https://api.openai.com/v1`. |
| `LLM_MODEL` | Model name understood by that API. |
| `DATABASE_URL` | SQLAlchemy URL for PostgreSQL 16 + pgvector. |
| `ALLOW_REAL_MODELS` | Set `true` only after installing `pip install -e ".[retrieval]"` and providing model weights. |
| `EMBEDDING_PROVIDER` | `hash` (default) or `bge-m3`. |
| `RERANKER_PROVIDER` | `lexical` (default) or `bge-reranker-v2-m3`. |
| `PORT` | Listen port. Defaults to `8000`. Hugging Face Spaces typically uses `7860`. |

Never commit real API keys. The public demo is designed to stay useful with every optional variable unset.
