"""API contract tests for the Phase 0 endpoints."""

from fastapi.testclient import TestClient

from rights_rag.constants import MVP_DOMAIN_IDS, REQUIRED_EU_CELEX


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "rights-rag"
    assert payload["phase"] == "foundation"
    assert payload["version"]


def test_sources_lists_mvp_domains_and_eu_acts(client: TestClient) -> None:
    response = client.get("/sources")
    assert response.status_code == 200
    payload = response.json()
    domain_ids = [domain["id"] for domain in payload["domains"]]
    assert domain_ids == list(MVP_DOMAIN_IDS) or set(domain_ids) == set(MVP_DOMAIN_IDS)
    celex_ids = {document["celex"] for document in payload["documents"] if document.get("celex")}
    for celex in REQUIRED_EU_CELEX:
        assert celex in celex_ids
    lex_sources = [source for source in payload["sources"] if source["id"] == "lex-bg-manual"]
    assert len(lex_sources) == 1
    assert lex_sources[0]["fetch_method"] == "manual_verification_only"
    assert lex_sources[0]["compliance"]["automated_fetch_allowed"] is False
