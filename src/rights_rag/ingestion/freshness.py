"""Compare recorded EU act versions with CELLAR SPARQL consolidated lists."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from rights_rag.ingestion.cellar import CellarClient, CellarError, cellar_client_from_registry
from rights_rag.schemas.sources import RegistryDocument, SourceRegistry
from rights_rag.sources.loader import load_source_registry, resolve_sources_path

SNAPSHOT_NAME = "cellar_consolidated_snapshot.json"
VersionLister = Callable[[str], list[str]]


class FreshnessError(RuntimeError):
    """Raised when version freshness cannot be checked."""


@dataclass(frozen=True)
class ActFreshness:
    document_id: str
    celex: str
    title_en: str
    recorded_versions: list[str]
    recorded_latest: str | None
    recorded_latest_date: str | None
    remote_versions: list[str]
    remote_latest: str | None
    remote_latest_date: str | None
    newer_versions: list[str] = field(default_factory=list)
    status: str = "current"
    notes: str | None = None


@dataclass(frozen=True)
class FreshnessReport:
    checked_at: str
    mode: str
    acts: list[ActFreshness]

    @property
    def updates_available(self) -> bool:
        return any(act.status == "update_available" for act in self.acts)

    def to_dict(self) -> dict[str, object]:
        return {
            "checked_at": self.checked_at,
            "mode": self.mode,
            "updates_available": self.updates_available,
            "acts": [asdict(act) for act in self.acts],
        }


def default_snapshot_path() -> Path:
    return resolve_sources_path().parent / SNAPSHOT_NAME


def load_offline_snapshot(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        raise FreshnessError(f"offline CELLAR snapshot not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FreshnessError(f"invalid offline snapshot JSON: {path}") from exc
    acts = payload.get("acts")
    if not isinstance(acts, dict):
        raise FreshnessError("offline snapshot must contain an 'acts' mapping")
    parsed: dict[str, list[str]] = {}
    for celex, versions in acts.items():
        if not isinstance(versions, list):
            raise FreshnessError(f"snapshot versions for {celex} must be a list")
        parsed[str(celex)] = [str(item) for item in versions]
    return parsed


def consolidated_date(celex: str) -> date | None:
    if "-" not in celex:
        return None
    suffix = celex.rsplit("-", 1)[-1]
    if len(suffix) != 8 or not suffix.isdigit():
        return None
    try:
        return date(int(suffix[:4]), int(suffix[4:6]), int(suffix[6:8]))
    except ValueError:
        return None


def recorded_versions(document: RegistryDocument) -> list[str]:
    labels: list[str] = []
    for version in document.versions:
        label = version.celex or version.version_label
        if label:
            labels.append(label)
    return labels


def latest_consolidated(versions: list[str]) -> tuple[str | None, date | None]:
    dated = [(item, consolidated_date(item)) for item in versions]
    dated = [(item, value) for item, value in dated if value is not None]
    if not dated:
        return None, None
    item, value = max(dated, key=lambda pair: pair[1] or date.min)
    return item, value


def compare_act(document: RegistryDocument, remote_versions: list[str]) -> ActFreshness:
    recorded = recorded_versions(document)
    recorded_latest, recorded_date = latest_consolidated(recorded)
    remote_latest, remote_date = latest_consolidated(remote_versions)
    if recorded_date is None:
        newer = [item for item in remote_versions if item not in recorded]
    else:
        newer = [
            item
            for item in remote_versions
            if (consolidated_date(item) or date.min) > recorded_date
        ]
    notes = None
    if document.celex == "32004R0261" and "02004R0261-20271023" in recorded:
        notes = (
            "02004R0261-20271023 is recorded as a future version and is not treated as in force "
            "before 23 October 2027."
        )
    return ActFreshness(
        document_id=document.id,
        celex=document.celex or "",
        title_en=document.title_en,
        recorded_versions=recorded,
        recorded_latest=recorded_latest,
        recorded_latest_date=recorded_date.isoformat() if recorded_date else None,
        remote_versions=list(remote_versions),
        remote_latest=remote_latest,
        remote_latest_date=remote_date.isoformat() if remote_date else None,
        newer_versions=newer,
        status="update_available" if newer else "current",
        notes=notes,
    )


def check_updates(
    *,
    offline: bool = False,
    registry: SourceRegistry | None = None,
    snapshot_path: Path | None = None,
    lister: VersionLister | None = None,
    client: CellarClient | None = None,
) -> FreshnessReport:
    loaded = registry or load_source_registry()
    mode = "offline" if offline else "cellar_sparql"
    owns_client = False
    version_lister = lister
    snapshot: Mapping[str, list[str]] | None = None

    if version_lister is None and offline:
        snapshot = load_offline_snapshot(snapshot_path or default_snapshot_path())

        def _offline_lister(celex: str) -> list[str]:
            assert snapshot is not None
            return list(snapshot.get(celex, []))

        version_lister = _offline_lister
    elif version_lister is None:
        if client is None:
            client = cellar_client_from_registry(loaded)
            owns_client = True
        version_lister = client.list_consolidated_versions

    acts: list[ActFreshness] = []
    try:
        for document in loaded.documents:
            if document.jurisdiction != "EU" or not document.celex:
                continue
            try:
                remote = version_lister(document.celex)
            except CellarError as exc:
                raise FreshnessError(str(exc)) from exc
            acts.append(compare_act(document, remote))
    finally:
        if owns_client and client is not None:
            client.close()

    return FreshnessReport(
        checked_at=loaded.verified_at.isoformat(),
        mode=mode,
        acts=acts,
    )


def format_report(report: FreshnessReport) -> str:
    lines = [
        f"Mode: {report.mode}",
        f"Registry verified at: {report.checked_at}",
        f"Updates available: {'yes' if report.updates_available else 'no'}",
        "",
    ]
    for act in report.acts:
        recorded = f"{act.recorded_latest or '—'} ({act.recorded_latest_date or 'n/a'})"
        remote = f"{act.remote_latest or '—'} ({act.remote_latest_date or 'n/a'})"
        lines.append(f"{act.celex}  {act.title_en}")
        lines.append(f"  recorded latest: {recorded}")
        lines.append(f"  CELLAR latest:   {remote}")
        lines.append(f"  status: {act.status}")
        if act.newer_versions:
            lines.append(f"  newer: {', '.join(act.newer_versions)}")
        if act.notes:
            lines.append(f"  note: {act.notes}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
