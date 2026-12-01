#!/usr/bin/env python3
"""Synchronize every MATRIX component and internal requirement to VERSION."""

from __future__ import annotations

import argparse
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
VERSION_FILE = ROOT / "VERSION"
PROJECT_VERSION = re.compile(r'(?m)^version = "[^"]+"$')
MATRIX_REQUIREMENT = re.compile(
    r'("matrix-[a-z0-9-]+(?:\[[^"]+\])?==)[^";]+'
)
PRERELEASE_VERSION = re.compile(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)")
CURRENT_VERSION_SURFACES = (
    ROOT / "CITATION.cff",
    ROOT / "docs" / "RELEASE_MATRIX.md",
    ROOT / "docs" / "ORACLE_QUICKSTART.md",
    ROOT / "docs" / "MORPHEUS_QUICKSTART.md",
    ROOT / "docs" / "manuals" / "oracle_manual.tex",
    ROOT / "docs" / "manuals" / "morpheus_manual.tex",
)


def canonical_version() -> str:
    version = VERSION_FILE.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?", version):
        raise ValueError(f"invalid canonical MATRIX version: {version!r}")
    return version


def pyprojects() -> tuple[Path, ...]:
    return (ROOT / "pyproject.toml", *sorted((ROOT / "packages").glob("*/pyproject.toml")))


def synchronized_text(text: str, version: str) -> str:
    updated, count = PROJECT_VERSION.subn(f'version = "{version}"', text, count=1)
    if count != 1:
        raise ValueError("pyproject must contain exactly one project version")
    return MATRIX_REQUIREMENT.sub(rf"\g<1>{version}", updated)


def synchronized_version_surface(path: Path, text: str, version: str) -> str:
    if PRERELEASE_VERSION.search(text) is None:
        raise ValueError(f"current release surface has no version token: {path}")
    updated = PRERELEASE_VERSION.sub(version, text)
    if path == ROOT / "docs" / "RELEASE_MATRIX.md":
        match = re.search(r"rc(\d+)$", version)
        if match is not None:
            updated = re.sub(
                r"(?m)^Release candidate \d+",
                f"Release candidate {match.group(1)}",
                updated,
                count=1,
            )
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    version = canonical_version()
    stale: list[Path] = []
    for path in pyprojects():
        original = path.read_text(encoding="utf-8")
        expected = synchronized_text(original, version)
        if original == expected:
            continue
        stale.append(path)
        if args.write:
            path.write_text(expected, encoding="utf-8")

    for path in CURRENT_VERSION_SURFACES:
        original = path.read_text(encoding="utf-8")
        expected = synchronized_version_surface(path, original, version)
        if original == expected:
            continue
        stale.append(path)
        if args.write:
            path.write_text(expected, encoding="utf-8")

    if stale and args.check:
        for path in stale:
            print(path.relative_to(ROOT))
        print(f"{len(stale)} version-controlled surfaces differ from VERSION={version}")
        return 1
    action = "updated" if args.write else "verified"
    print(
        f"{action} {len(pyprojects())} pyproject files and "
        f"{len(CURRENT_VERSION_SURFACES)} release surfaces at MATRIX {version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
