"""Validate public deployment manifests and PORT handling."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

from rights_rag.config import get_settings

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_is_non_root_and_honours_port_and_health() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    entrypoint = (ROOT / "deploy" / "docker-entrypoint.sh").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "/health" in dockerfile
    assert "PORT" in dockerfile
    assert "docker-entrypoint.sh" in dockerfile
    assert 'PORT="${PORT:-${API_PORT:-8000}}"' in entrypoint
    assert "rights-rag serve" in entrypoint
    assert (ROOT / "deploy" / "docker-entrypoint.sh").stat().st_mode & 0o111


def test_render_blueprint_uses_docker_and_health_check() -> None:
    payload = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    service = payload["services"][0]
    assert service["runtime"] == "docker"
    assert service["healthCheckPath"] == "/health"
    env = {item["key"]: item.get("value") for item in service["envVars"]}
    assert env["EMBEDDING_PROVIDER"] == "hash"
    assert env["ALLOW_REAL_MODELS"] == "false"


def test_fly_toml_has_health_check_and_autostop() -> None:
    payload = tomllib.loads((ROOT / "fly.toml").read_text(encoding="utf-8"))
    assert payload["env"]["PORT"] == "8000"
    service = payload["http_service"]
    assert service["internal_port"] == 8000
    assert service["auto_stop_machines"] == "stop"
    assert service["auto_start_machines"] is True
    assert service["checks"][0]["path"] == "/health"


def test_hf_space_readme_sets_docker_port() -> None:
    readme = (ROOT / "deploy" / "hf-space" / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n")
    header = readme.split("---", 2)[1]
    metadata = yaml.safe_load(header)
    assert metadata["sdk"] == "docker"
    assert metadata["app_port"] == 7860
    assert "PORT=7860" in readme


def test_settings_prefer_paas_port(monkeypatch) -> None:
    monkeypatch.setenv("API_PORT", "8000")
    monkeypatch.setenv("PORT", "7860")
    get_settings.cache_clear()
    assert get_settings().api_port == 7860
    monkeypatch.delenv("PORT")
    get_settings.cache_clear()
    assert get_settings().api_port == 8000
