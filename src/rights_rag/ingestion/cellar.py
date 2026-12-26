"""CELLAR REST and SPARQL client for official EU legal acts."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from rights_rag.config import Settings, get_settings
from rights_rag.constants import LanguageCode
from rights_rag.ingestion.textutil import sha256_bytes
from rights_rag.schemas.sources import CellarConfig, SourceRegistry

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
FORMAT_EXTENSIONS = {
    "formex": ".zip",
    "xhtml": ".xhtml",
    "html": ".html",
}


class CellarError(RuntimeError):
    """Raised when CELLAR cannot return a usable legal text."""


@dataclass(frozen=True)
class CellarFetchResult:
    celex: str
    language: LanguageCode
    content_format: str
    payload: bytes
    sha256: str
    source_url: str
    retrieved_at: datetime
    storage_path: Path
    from_cache: bool
    content_type: str | None = None
    unchanged: bool = False


class CellarClient:
    """Polite unauthenticated client for publications.europa.eu CELLAR."""

    def __init__(
        self,
        cellar: CellarConfig,
        *,
        raw_root: Path | None = None,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
        sleep: Any = time.sleep,
    ) -> None:
        self.cellar = cellar
        self.settings = settings or get_settings()
        self.raw_root = Path(raw_root or self.settings.raw_data_path)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=self.settings.cellar_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": self.settings.cellar_user_agent},
        )
        self._sleep = sleep
        self._last_request_at = 0.0

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> CellarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def resource_url(self, celex: str) -> str:
        return f"{self.cellar.rest_base.rstrip('/')}/{quote(celex, safe='-')}"

    def cache_dir(self, celex: str, language: LanguageCode) -> Path:
        return self.raw_root / "cellar" / celex / language

    def fetch_act(
        self,
        celex: str,
        language: LanguageCode,
        *,
        refresh: bool = False,
        preferred_formats: list[str] | None = None,
    ) -> CellarFetchResult:
        formats = preferred_formats or list(self.cellar.fallback_formats)
        cached = None if refresh else self._read_cache(celex, language)
        if cached is not None:
            return cached

        errors: list[str] = []
        for accept in formats:
            try:
                response = self._request(
                    "GET",
                    self.resource_url(celex),
                    headers={
                        "Accept": accept,
                        "Accept-Language": self.cellar.language_headers[language],
                    },
                )
            except CellarError as exc:
                errors.append(f"{accept}: {exc}")
                continue

            if response.status_code == 404:
                errors.append(f"{accept}: HTTP 404")
                continue
            if response.status_code >= 400:
                errors.append(f"{accept}: HTTP {response.status_code}")
                continue
            if not response.content:
                errors.append(f"{accept}: empty body")
                continue

            content_format = detect_content_format(accept, response)
            result = self._write_cache(
                celex=celex,
                language=language,
                content_format=content_format,
                payload=response.content,
                source_url=str(response.url),
                content_type=response.headers.get("content-type"),
                previous_sha256=self._cached_sha256(celex, language),
            )
            return result

        raise CellarError(
            f"CELLAR returned no usable {language} content for {celex}: {'; '.join(errors)}"
        )

    def list_consolidated_versions(self, base_celex: str) -> list[str]:
        """Return consolidated CELEX ids such as 02016R0679-20160504."""
        prefix = consolidated_prefix(base_celex)
        query = f"""
PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT DISTINCT ?celex WHERE {{
  ?work cdm:resource_legal_id_celex ?celex .
  FILTER(STRSTARTS(STR(?celex), "{prefix}"))
}}
ORDER BY ?celex
""".strip()
        response = self._request(
            "POST",
            self.cellar.sparql_endpoint,
            data={"query": query},
            headers={"Accept": "application/sparql-results+json"},
        )
        if response.status_code >= 400:
            raise CellarError(f"CELLAR SPARQL failed for {base_celex}: HTTP {response.status_code}")
        payload = response.json()
        versions = [
            binding["celex"]["value"]
            for binding in payload.get("results", {}).get("bindings", [])
            if binding.get("celex", {}).get("value")
        ]
        sidecar = self.raw_root / "cellar" / base_celex / "consolidated_versions.json"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(json.dumps(versions, indent=2), encoding="utf-8")
        return versions

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        last_error: Exception | None = None
        attempts = max(1, self.settings.cellar_max_retries)
        for attempt in range(1, attempts + 1):
            self._pause()
            try:
                response = self._client.request(method, url, **kwargs)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == attempts:
                    break
                self._sleep(min(8.0, 0.5 * 2 ** (attempt - 1)))
                continue
            if response.status_code in RETRYABLE_STATUS and attempt < attempts:
                retry_after = response.headers.get("retry-after")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else 0.5 * 2 ** (attempt - 1)
                )
                self._sleep(min(8.0, delay))
                continue
            return response
        raise CellarError(f"CELLAR request failed for {url}: {last_error}")

    def _pause(self) -> None:
        pause = self.settings.cellar_request_pause_seconds
        if pause <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        if self._last_request_at and elapsed < pause:
            self._sleep(pause - elapsed)
        self._last_request_at = time.monotonic()

    def _cache_paths(
        self, celex: str, language: LanguageCode, content_format: str
    ) -> tuple[Path, Path]:
        directory = self.cache_dir(celex, language)
        payload_path = directory / f"content{FORMAT_EXTENSIONS.get(content_format, '.bin')}"
        meta_path = directory / "metadata.json"
        return payload_path, meta_path

    def _cached_sha256(self, celex: str, language: LanguageCode) -> str | None:
        meta_path = self.cache_dir(celex, language) / "metadata.json"
        if not meta_path.is_file():
            return None
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        value = metadata.get("sha256")
        return str(value) if value else None

    def _read_cache(self, celex: str, language: LanguageCode) -> CellarFetchResult | None:
        directory = self.cache_dir(celex, language)
        meta_path = directory / "metadata.json"
        if not meta_path.is_file():
            return None
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        content_format = str(metadata.get("content_format") or "")
        payload_path = directory / str(metadata.get("filename") or "")
        if not payload_path.is_file():
            payload_path, _ = self._cache_paths(celex, language, content_format)
        if not payload_path.is_file():
            return None
        payload = payload_path.read_bytes()
        digest = sha256_bytes(payload)
        retrieved_raw = metadata.get("retrieved_at")
        retrieved_at = (
            datetime.fromisoformat(retrieved_raw)
            if isinstance(retrieved_raw, str)
            else datetime.now(UTC)
        )
        return CellarFetchResult(
            celex=celex,
            language=language,
            content_format=content_format,
            payload=payload,
            sha256=digest,
            source_url=str(metadata.get("source_url") or self.resource_url(celex)),
            retrieved_at=retrieved_at,
            storage_path=payload_path,
            from_cache=True,
            content_type=metadata.get("content_type"),
            unchanged=digest == metadata.get("sha256"),
        )

    def _write_cache(
        self,
        *,
        celex: str,
        language: LanguageCode,
        content_format: str,
        payload: bytes,
        source_url: str,
        content_type: str | None,
        previous_sha256: str | None,
    ) -> CellarFetchResult:
        digest = sha256_bytes(payload)
        payload_path, meta_path = self._cache_paths(celex, language, content_format)
        payload_path.parent.mkdir(parents=True, exist_ok=True)
        payload_path.write_bytes(payload)
        retrieved_at = datetime.now(UTC)
        metadata = {
            "celex": celex,
            "language": language,
            "content_format": content_format,
            "filename": payload_path.name,
            "sha256": digest,
            "source_url": source_url,
            "canonical_url": self.resource_url(celex),
            "retrieved_at": retrieved_at.isoformat(),
            "content_type": content_type,
            "bytes": len(payload),
        }
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        return CellarFetchResult(
            celex=celex,
            language=language,
            content_format=content_format,
            payload=payload,
            sha256=digest,
            source_url=source_url,
            retrieved_at=retrieved_at,
            storage_path=payload_path,
            from_cache=False,
            content_type=content_type,
            unchanged=previous_sha256 == digest,
        )


def detect_content_format(accept: str, response: httpx.Response) -> str:
    content_type = (response.headers.get("content-type") or "").lower()
    accept_l = accept.lower()
    body = response.content[:32]
    if "zip" in accept_l or "zip" in content_type or body.startswith(b"PK"):
        return "formex"
    if "xhtml" in accept_l or "xhtml" in content_type:
        return "xhtml"
    if body.lstrip().startswith(b"<?xml") or b"<html" in response.content[:400].lower():
        if b"xhtml" in response.content[:500].lower():
            return "xhtml"
        return "html"
    return "html"


def consolidated_prefix(base_celex: str) -> str:
    if base_celex.startswith("0"):
        return base_celex.split("-", 1)[0]
    if len(base_celex) >= 6 and base_celex[0] == "3":
        return "0" + base_celex[1:]
    return base_celex


def original_celex_from_consolidated(celex: str) -> str | None:
    """Map 02004R0261-20050217 to the original act CELEX 32004R0261."""
    if not celex.startswith("0") or "-" not in celex:
        return None
    stem = celex.split("-", 1)[0]
    if len(stem) < 2:
        return None
    return "3" + stem[1:]


def cellar_client_from_registry(
    registry: SourceRegistry,
    *,
    raw_root: Path | None = None,
    http_client: httpx.Client | None = None,
) -> CellarClient:
    return CellarClient(registry.cellar, raw_root=raw_root, http_client=http_client)
