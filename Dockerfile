FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    PORT=8000 \
    SOURCES_PATH=/app/data/sources/sources.yml \
    RETRIEVAL_JSONL_PATH=/app/eval/corpus/mvp_retrieval_corpus.jsonl \
    EMBEDDING_PROVIDER=hash \
    RERANKER_PROVIDER=lexical \
    ALLOW_REAL_MODELS=false

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/sources ./data/sources
COPY data/cross_references.json ./data/cross_references.json
COPY eval/corpus ./eval/corpus
COPY tests/fixtures ./tests/fixtures
COPY alembic.ini ./
COPY alembic ./alembic
COPY deploy/docker-entrypoint.sh /app/deploy/docker-entrypoint.sh

RUN pip install --upgrade pip && pip install . \
    && chmod +x /app/deploy/docker-entrypoint.sh \
    && useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT') or os.environ.get('API_PORT') or '8000'; urllib.request.urlopen('http://127.0.0.1:%s/health' % port, timeout=4)"

CMD ["/app/deploy/docker-entrypoint.sh"]
