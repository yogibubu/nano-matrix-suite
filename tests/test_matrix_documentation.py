from __future__ import annotations

from pathlib import Path
import re


_ADR_FILENAME = re.compile(r"ADR-(\d{4})-[A-Z0-9-]+\.md")
_ADR_HEADING = re.compile(r"# ADR[- ](\d{4})(?::| —| -)")


def test_architecture_decision_records_have_unique_matching_identifiers() -> None:
    repository = Path(__file__).resolve().parents[1]
    adr_paths = sorted((repository / "docs" / "architecture").glob("ADR-*.md"))
    identifiers: dict[str, Path] = {}
    violations: list[str] = []

    for path in adr_paths:
        filename_match = _ADR_FILENAME.fullmatch(path.name)
        if filename_match is None:
            violations.append(f"invalid ADR filename: {path.name}")
            continue
        identifier = filename_match.group(1)
        if identifier in identifiers:
            violations.append(
                f"duplicate ADR-{identifier}: {identifiers[identifier].name}, {path.name}"
            )
        identifiers[identifier] = path

        first_line = path.read_text(encoding="utf-8").splitlines()[0]
        heading_match = _ADR_HEADING.match(first_line)
        if heading_match is None or heading_match.group(1) != identifier:
            violations.append(
                f"ADR filename/header mismatch: {path.name}: {first_line}"
            )

    assert adr_paths
    assert violations == []
