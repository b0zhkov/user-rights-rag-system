"""Demo UI routes and static assets."""

from fastapi.testclient import TestClient

from rights_rag.retrieval.service import set_retriever


def test_home_serves_bilingual_demo_html(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    body = response.text
    assert "Правата ми" in body
    assert "AI Act" in body or "изкуствения интелект" in body
    assert "лични данни" in body
    assert "/static/app.js" in body
    assert "/static/app.css" in body
    assert 'data-lang="bg"' in body
    assert 'data-lang="en"' in body


def test_static_assets_are_served(client: TestClient) -> None:
    css = client.get("/static/app.css")
    js = client.get("/static/app.js")
    assert css.status_code == 200
    assert js.status_code == 200
    assert "text/css" in css.headers["content-type"]
    assert "javascript" in js.headers["content-type"]
    assert "--paper" in css.text
    assert "I18N" in js.text
    assert "Can I return the goods?" in js.text
    assert "Как да си сменя името?" in js.text
    assert "Sources & versions" in js.text
    assert "conversation_history" in js.text
    assert "New conversation" in js.text
    assert "Нов разговор" in js.text
    assert "Bulgarian Law & Enforcement Authority" in js.text
    assert "Българско законодателство и компетентен орган" in js.text
    assert "national_references" in js.text
    home = client.get("/")
    assert "reset-conversation" in home.text
    assert 'id="thread"' in home.text
    favicon = client.get("/static/favicon.svg")
    assert favicon.status_code == 200
    assert "svg" in favicon.headers["content-type"]


def test_ui_ask_round_trip_records_trace(client: TestClient) -> None:
    set_retriever(None)
    asked = client.post(
        "/ask",
        json={"question": "I want my personal data deleted.", "force_extractive": True},
    )
    assert asked.status_code == 200
    payload = asked.json()
    assert payload["answer"]["citations"]
    assert payload["trace"]["original_query"]
    traces = client.get("/traces")
    assert traces.status_code == 200
    body = traces.json()
    assert body["count"] == 1
    assert body["capacity"] == 50
    assert body["traces"][0]["domain"] == "personal_data"
    sources = client.get("/sources")
    assert sources.status_code == 200
    assert sources.json()["documents"]
