FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    SOURCES_PATH=/app/data/sources/sources.yml \
    RETRIEVAL_JSONL_PATH=/app/eval/corpus/mvp_retrieval_corpus.jsonl

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/sources ./data/sources
COPY data/cross_references.json ./data/cross_references.json
COPY eval/corpus ./eval/corpus
COPY tests/fixtures ./tests/fixtures
COPY alembic.ini ./
COPY alembic ./alembic

RUN pip install --upgrade pip && pip install .

EXPOSE 8000

CMD ["rights-rag", "serve", "--host", "0.0.0.0", "--port", "8000"]
