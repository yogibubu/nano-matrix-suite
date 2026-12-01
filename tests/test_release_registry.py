import json
from pathlib import Path

import pytest

from tools.release.release_registry import (
    QUALIFIED,
    register_qualified_report,
    require_qualified,
)


def _report(path: Path, *, status: str = "PASS") -> Path:
    path.write_text(
        json.dumps(
            {
                "status": status,
                "generated_at_utc": "2026-09-23T00:00:00+00:00",
                "tag": {
                    "tag": "release-v1",
                    "commit": "a" * 40,
                    "tag_object": "b" * 40,
                    "verification": "CRYPTOGRAPHICALLY_VERIFIED",
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_registry_accepts_only_cryptographically_qualified_gate(tmp_path: Path) -> None:
    report = _report(tmp_path / "report.json")
    registry = tmp_path / "release-index.json"

    payload = register_qualified_report(report, registry)

    assert payload["releases"]["release-v1"]["status"] == QUALIFIED
    assert require_qualified(registry, "release-v1")["commit"] == "a" * 40
    assert len(payload["releases"]["release-v1"]["report_sha256"]) == 64


def test_registry_rejects_failed_gate(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="only a PASS"):
        register_qualified_report(
            _report(tmp_path / "report.json", status="FAIL"),
            tmp_path / "release-index.json",
        )


def test_unknown_release_cannot_be_deployed(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not qualified"):
        require_qualified(tmp_path / "missing.json", "release-v1")
