"""Read-only audit for obsolete KEYMAKER aliases and deployment paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any


AUDIT_SCHEMA = "matrix.keymaker.configuration_audit.v1"
OBSOLETE_MARKERS = ("~/matrix", "/matrix/bin", "matrix-status")


def audit_obsolete_configuration(
    *,
    profile_dir: Path | str | None = None,
) -> dict[str, Any]:
    directory = Path(profile_dir or (Path.home() / ".config" / "matrix")).expanduser().resolve()
    files = (directory / "environment.json", directory / "environment.sh")
    findings: list[dict[str, Any]] = []
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), 1):
            for marker in OBSOLETE_MARKERS:
                if marker in line:
                    findings.append(
                        {
                            "path": str(path),
                            "line": line_number,
                            "marker": marker,
                            "action": "review_and_approve_before_change",
                        }
                    )
    return {
        "schema": AUDIT_SCHEMA,
        "profile_dir": str(directory),
        "findings": findings,
        "status": "PASS" if not findings else "REVIEW_REQUIRED",
        "changes_made": False,
        "destructive_actions": False,
    }
