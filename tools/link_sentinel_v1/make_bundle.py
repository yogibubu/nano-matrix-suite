#!/usr/bin/env python3
"""Export a self-contained collaborator bundle, including schemas and spec."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    repository = source.parents[1]
    destination = args.destination.resolve()
    if destination.exists():
        if not args.force:
            raise FileExistsError(f"destination already exists: {destination}")
        shutil.rmtree(destination)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    schema_source = repository / "docs" / "specifications" / "schemas"
    shutil.copytree(schema_source, destination / "schemas")
    shutil.copy2(
        repository / "docs" / "specifications" / "link_sentinel_protocol_v1.md",
        destination / "PROTOCOL.md",
    )
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
