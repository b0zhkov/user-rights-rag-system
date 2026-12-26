"""Load and validate the YAML source registry."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from rights_rag.config import get_settings
from rights_rag.constants import REQUIRED_EU_CELEX
from rights_rag.schemas.sources import SourceRegistry


class SourceRegistryError(ValueError):
    """Raised when the source registry is missing or invalid."""


def load_source_registry(path: Path | None = None) -> SourceRegistry:
    registry_path = path or _resolve_sources_path()
    if not registry_path.is_file():
        raise SourceRegistryError(f"source registry not found: {registry_path}")

    try:
        raw = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SourceRegistryError(f"invalid YAML in {registry_path}") from exc

    if not isinstance(raw, dict):
        raise SourceRegistryError("source registry must be a YAML mapping")

    try:
        registry = SourceRegistry.model_validate(raw)
    except ValidationError as exc:
        raise SourceRegistryError(str(exc)) from exc

    _assert_required_eu_acts(registry)
    _assert_lex_bg_not_automated(registry)
    return registry


def _resolve_sources_path() -> Path:
    configured = get_settings().sources_path
    if configured.is_file():
        return configured
    candidates = [
        Path.cwd() / "data" / "sources" / "sources.yml",
        Path("/app/data/sources/sources.yml"),
        Path(__file__).resolve().parents[3] / "data" / "sources" / "sources.yml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return configured


def _assert_required_eu_acts(registry: SourceRegistry) -> None:
    celex_ids = {document.celex for document in registry.documents if document.celex}
    missing = [celex for celex in REQUIRED_EU_CELEX if celex not in celex_ids]
    if missing:
        raise SourceRegistryError(f"registry is missing required EU CELEX identifiers: {missing}")

    passenger = next(document for document in registry.documents if document.celex == "32004R0261")
    notes = " ".join(
        part
        for part in [
            passenger.notes or "",
            *[version.notes or "" for version in passenger.versions],
        ]
    )
    if "2026/2202" not in notes and "32026R2202" not in notes:
        raise SourceRegistryError(
            "Regulation 261/2004 must note amending Regulation (EU) 2026/2202"
        )


def _assert_lex_bg_not_automated(registry: SourceRegistry) -> None:
    for source in registry.sources:
        blob = f"{source.id} {source.homepage} {' '.join(source.urls.values())}".lower()
        if "lex.bg" in blob and (
            source.compliance.automated_fetch_allowed
            or source.fetch_method != "manual_verification_only"
        ):
            raise SourceRegistryError("lex.bg must not be configured for automated scraping")
