#!/usr/bin/env python3
"""Import each MATRIX package with only its required internal closure visible."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tools" / "matrix_dependency_baseline.json"


def _requirement_name(requirement: str) -> str:
    return re.split(r"[<>=!~;\[]", requirement.strip(), maxsplit=1)[0].strip()


def _metadata() -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for pyproject in sorted((ROOT / "packages").glob("*/pyproject.toml")):
        metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        project = metadata["project"]
        source = pyproject.parent / "src"
        roots = tuple(
            sorted(
                path.name
                for path in source.iterdir()
                if path.is_dir()
                and path.name.startswith("matrix_")
                and (path / "__init__.py").is_file()
            )
        )
        result[str(project["name"])] = {
            "source": str(source),
            "roots": roots,
            "release": metadata.get("tool", {}).get("matrix", {}).get("release")
            is not False,
            "required": tuple(
                sorted(
                    _requirement_name(str(requirement))
                    for requirement in project.get("dependencies", ())
                    if str(requirement).startswith("matrix-")
                )
            ),
        }
    return result


def _default_packages(metadata: dict[str, dict[str, object]]) -> tuple[str, ...]:
    return tuple(
        sorted(name for name, record in metadata.items() if record["release"])
    )


def _frozen_edges() -> dict[str, set[str]]:
    payload = json.loads(BASELINE.read_text(encoding="utf-8"))
    edges: dict[str, set[str]] = {}
    for edge in payload.get("undeclared_edges", ()):
        source, target = str(edge).split(" -> ", 1)
        edges.setdefault(source, set()).add(target)
    return edges


def _closure(
    package: str,
    metadata: dict[str, dict[str, object]],
    frozen_edges: dict[str, set[str]],
) -> set[str]:
    pending = [package]
    result: set[str] = set()
    while pending:
        current = pending.pop()
        if current in result:
            continue
        result.add(current)
        dependencies = set(metadata[current]["required"])
        dependencies.update(frozen_edges.get(current, ()))
        pending.extend(dependency for dependency in dependencies if dependency in metadata)
    return result


_IMPORT_SCRIPT = r"""
import importlib
import json
import sys

payload = json.loads(sys.argv[1])
sys.path[:0] = payload["paths"]
blocked = set(payload["blocked"])

class MatrixIsolationFinder:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in blocked:
            raise ModuleNotFoundError(
                f"isolated import blocked undeclared MATRIX package: {fullname}"
            )
        return None

sys.meta_path.insert(0, MatrixIsolationFinder())
for module in payload["modules"]:
    importlib.import_module(module)
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="append", default=[])
    args = parser.parse_args(argv)

    metadata = _metadata()
    frozen_edges = _frozen_edges()
    selected = tuple(args.package) if args.package else _default_packages(metadata)
    unknown = sorted(set(selected) - set(metadata))
    if unknown:
        raise ValueError(f"unknown MATRIX packages: {', '.join(unknown)}")
    root_owner = {
        root: package
        for package, record in metadata.items()
        for root in record["roots"]
    }
    failures: list[str] = []
    for package in selected:
        allowed = _closure(package, metadata, frozen_edges)
        payload = {
            "paths": [metadata[name]["source"] for name in sorted(allowed)],
            "modules": list(metadata[package]["roots"]),
            "blocked": sorted(
                root for root, owner in root_owner.items() if owner not in allowed
            ),
        }
        completed = subprocess.run(
            [sys.executable, "-B", "-I", "-c", _IMPORT_SCRIPT, json.dumps(payload)],
            cwd=ROOT.parent,
            text=True,
            capture_output=True,
        )
        if completed.returncode:
            detail = (completed.stderr or completed.stdout).strip().splitlines()
            failures.append(f"{package}: {detail[-1] if detail else 'import failed'}")
        else:
            print(f"{package}: isolated import passed")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"isolated import gate passed for {len(selected)} MATRIX packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
