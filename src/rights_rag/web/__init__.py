"""Bundled bilingual demo UI assets served by FastAPI."""

from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parent
STATIC_DIR = WEB_ROOT / "static"
INDEX_PATH = STATIC_DIR / "index.html"

__all__ = ["INDEX_PATH", "STATIC_DIR", "WEB_ROOT"]
