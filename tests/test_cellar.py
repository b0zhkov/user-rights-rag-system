"""Offline CELLAR client tests using a mock transport."""

from pathlib import Path

import httpx

from rights_rag.ingestion.cellar import (
    CellarClient,
    consolidated_prefix,
    original_celex_from_consolidated,
)
from rights_rag.sources.loader import load_source_registry
from tests.conftest import SOURCES_PATH

FIXTURES = Path(__file__).parent / "fixtures" / "eu"


def _client(handler, tmp_path: Path) -> CellarClient:
    registry = load_source_registry(SOURCES_PATH)
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport, follow_redirects=True)
    client = CellarClient(
        registry.cellar,
        raw_root=tmp_path,
        http_client=http_client,
        sleep=lambda _seconds: None,
    )
    client.settings.cellar_request_pause_seconds = 0
    return client


def test_fetch_prefers_formex_and_caches_payload(tmp_path: Path) -> None:
    payload = (FIXTURES / "gdpr_excerpt_bg.formex.zip").read_bytes()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.headers.get("Accept", ""))
        assert request.headers["Accept-Language"] == "bul"
        return httpx.Response(
            200,
            content=payload,
            headers={"content-type": "application/zip"},
            request=request,
        )

    client = _client(handler, tmp_path)
    first = client.fetch_act("32016R0679", "bg")
    second = client.fetch_act("32016R0679", "bg")
    assert first.content_format == "formex"
    assert first.from_cache is False
    assert second.from_cache is True
    assert first.sha256 == second.sha256
    assert first.storage_path.is_file()
    assert calls == ["application/zip;mtype=fmx4"]


def test_fetch_falls_back_when_xhtml_is_missing(tmp_path: Path) -> None:
    html = (FIXTURES / "reg261_excerpt_en.html").read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        accept = request.headers.get("Accept", "")
        if "html" in accept and "xhtml" not in accept:
            return httpx.Response(200, content=html, headers={"content-type": "text/html"})
        return httpx.Response(404, content=b"missing", request=request)

    client = _client(handler, tmp_path)
    result = client.fetch_act("32004R0261", "en")
    assert result.content_format == "html"
    assert b"Article 1" in result.payload


def test_sparql_lists_consolidated_versions(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        return httpx.Response(
            200,
            json={
                "results": {
                    "bindings": [
                        {"celex": {"value": "02016R0679-20160504"}},
                    ]
                }
            },
        )

    client = _client(handler, tmp_path)
    versions = client.list_consolidated_versions("32016R0679")
    assert versions == ["02016R0679-20160504"]
    assert consolidated_prefix("32016R0679") == "02016R0679"
    assert original_celex_from_consolidated("02004R0261-20050217") == "32004R0261"
    assert original_celex_from_consolidated("32004R0261") is None
