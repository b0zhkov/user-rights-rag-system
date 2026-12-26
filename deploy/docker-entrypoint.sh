#!/bin/sh
set -eu

# Render, Fly.io, and many PaaS hosts inject PORT. Hugging Face Spaces uses 7860.
PORT="${PORT:-${API_PORT:-8000}}"
export PORT
export API_PORT="$PORT"

exec rights-rag serve --host "${API_HOST:-0.0.0.0}" --port "$PORT"
