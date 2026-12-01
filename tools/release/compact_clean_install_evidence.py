#!/usr/bin/env python3
"""Replace a disposable clean-install environment with compact proof records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact(output: Path) -> dict[str, object]:
    output = output.resolve()
    qualification_path = output / "qualification.json"
    payload = json.loads(qualification_path.read_text(encoding="utf-8"))
    environment = (output / "venv").resolve()
    if environment.parent != output or not environment.is_dir():
        raise RuntimeError(f"expected disposable clean-install environment: {environment}")
    native_records = {}
    for module, value in payload["native_modules"].items():
        artifact = Path(value).resolve()
        if not artifact.is_relative_to(environment) or not artifact.is_file():
            raise RuntimeError(f"native module escaped clean-install environment: {artifact}")
        native_records[module] = {
            "relative_path": str(artifact.relative_to(environment)),
            "sha256": _sha256(artifact),
        }
    payload["native_modules"] = native_records
    payload["environment_removed_after_validation"] = True
    qualification_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    shutil.rmtree(environment)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    payload = compact(arguments.output.expanduser())
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
