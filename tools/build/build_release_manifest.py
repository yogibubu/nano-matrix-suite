#!/usr/bin/env python3
"""Build a reproducible release manifest for a MATRIX checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path


SCHEMA = "matrix.release.manifest.v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_release_manifest(root: Path) -> dict[str, object]:
    """Return a validated manifest for every installable MATRIX component."""
    root = root.resolve()
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    package_manifests: list[dict[str, str]] = []

    for path in sorted(root.glob("packages/*/pyproject.toml")):
        manifest = tomllib.loads(path.read_text(encoding="utf-8"))
        if manifest.get("tool", {}).get("matrix", {}).get("release") is False:
            continue
        project = manifest["project"]
        package_name = str(project["name"])
        package_version = str(project["version"])
        if package_version != version:
            raise ValueError(
                f"{package_name} has version {package_version}, expected root VERSION {version}"
            )
        package_manifests.append(
            {
                "name": package_name,
                "path": str(path.relative_to(root)),
                "sha256": _sha256(path),
                "version": package_version,
            }
        )

    names = [entry["name"] for entry in package_manifests]
    if len(names) != len(set(names)):
        raise ValueError("duplicate MATRIX package names in release manifest")

    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    return {
        "schema": SCHEMA,
        "git_commit": commit,
        "version": version,
        "package_count": len(package_manifests),
        "package_manifests": package_manifests,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = build_release_manifest(args.root)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"RELEASE {payload['git_commit']} {payload['version']} "
        f"{payload['package_count']} packages"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
