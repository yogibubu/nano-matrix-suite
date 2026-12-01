#!/usr/bin/env python3
"""Materialize wheel-built native extensions for source-tree release tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile


def materialize(wheelhouse: Path, root: Path) -> tuple[Path, ...]:
    manifest = json.loads(
        (wheelhouse / "matrix-wheelhouse-manifest.json").read_text(encoding="utf-8")
    )
    written: list[Path] = []
    for wheel_record in manifest["wheels"]:
        members = wheel_record["native_extensions"]
        if not members:
            continue
        distribution = wheel_record["filename"].split("-", 1)[0].replace("_", "-")
        source_root = (root / "packages" / distribution / "src").resolve()
        wheel = wheelhouse / wheel_record["filename"]
        with zipfile.ZipFile(wheel) as archive:
            for member_name in members:
                member = PurePosixPath(member_name)
                if member.is_absolute() or ".." in member.parts:
                    raise RuntimeError(f"unsafe native wheel member: {member_name}")
                destination = (source_root / Path(*member.parts)).resolve()
                if not destination.is_relative_to(source_root):
                    raise RuntimeError(f"native wheel member escapes source root: {member_name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member_name) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
                written.append(destination)
    if not written:
        raise RuntimeError("wheelhouse contains no native extensions to materialize")
    return tuple(written)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    written = materialize(arguments.wheelhouse.expanduser().resolve(), root)
    print(json.dumps({"status": "PASS", "extensions": [str(path) for path in written]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
