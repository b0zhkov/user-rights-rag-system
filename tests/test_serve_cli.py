"""CLI coverage for the one-command demo server."""

from rights_rag.cli import main


def test_serve_parser_accepts_host_and_port(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(*, host: str | None = None, port: int | None = None, reload: bool | None = None):
        captured["host"] = host
        captured["port"] = port
        captured["reload"] = reload

    monkeypatch.setattr("rights_rag.cli.run_api", fake_run)
    main(["serve", "--host", "127.0.0.1", "--port", "8765"])
    assert captured == {"host": "127.0.0.1", "port": 8765, "reload": False}


def test_serve_uses_port_environment_variable(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(*, host: str | None = None, port: int | None = None, reload: bool | None = None):
        captured["host"] = host
        captured["port"] = port
        captured["reload"] = reload

    monkeypatch.setenv("PORT", "7860")
    monkeypatch.setattr("rights_rag.cli.run_api", fake_run)
    main(["serve"])
    assert captured["port"] == 7860
