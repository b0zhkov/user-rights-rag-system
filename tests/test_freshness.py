"""Offline version-freshness checks against the CELLAR snapshot."""

import json
from pathlib import Path

from rights_rag.cli import main
from rights_rag.ingestion.freshness import check_updates, compare_act
from rights_rag.sources.loader import load_source_registry
from tests.conftest import SOURCES_PATH

SNAPSHOT = SOURCES_PATH.parent / "cellar_consolidated_snapshot.json"


def test_offline_snapshot_reports_recorded_versions_as_current() -> None:
    report = check_updates(offline=True, snapshot_path=SNAPSHOT)
    assert report.mode == "offline"
    assert report.updates_available is False
    by_celex = {act.celex: act for act in report.acts}
    assert by_celex["32016R0679"].status == "current"
    assert by_celex["32011L0083"].remote_latest == "02011L0083-20260927"
    assert by_celex["32004R0261"].notes
    assert "2027" in (by_celex["32004R0261"].notes or "")


def test_newer_consolidated_version_is_flagged() -> None:
    registry = load_source_registry(SOURCES_PATH)
    gdpr = next(document for document in registry.documents if document.celex == "32016R0679")
    result = compare_act(gdpr, ["02016R0679-20160504", "02016R0679-20270101"])
    assert result.status == "update_available"
    assert result.newer_versions == ["02016R0679-20270101"]


def test_check_updates_cli_offline_json(capsys) -> None:
    main(["check-updates", "--offline", "--json", "--snapshot", str(SNAPSHOT)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "offline"
    assert payload["updates_available"] is False
    assert len(payload["acts"]) >= 4


def test_check_updates_cli_offline_text(capsys) -> None:
    main(["check-updates", "--offline"])
    output = capsys.readouterr().out
    assert "Updates available: no" in output
    assert "32016R0679" in output


def test_missing_offline_snapshot_exits(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    try:
        main(["check-updates", "--offline", "--snapshot", str(missing)])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected SystemExit for a missing snapshot")
