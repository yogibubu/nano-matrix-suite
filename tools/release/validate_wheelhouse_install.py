#!/usr/bin/env python3
"""Install one MATRIX wheelhouse into a fresh environment and qualify it."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


REQUIRED_NATIVE_MODULES = (
    "matrix_chem._chem_native",
    "matrix_link._optimizer_native",
    "matrix_mifune._mifune_native",
    "matrix_zaff._zaff_native",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    wheelhouse = arguments.wheelhouse.expanduser().resolve()
    output = arguments.output.expanduser().resolve()
    if output.exists():
        raise RuntimeError(f"clean-install output already exists: {output}")
    output.mkdir(parents=True)
    environment = output / "venv"
    subprocess.run((sys.executable, "-m", "venv", str(environment)), check=True)
    python = environment / "bin" / "python"
    clean_environment = os.environ.copy()
    clean_environment.pop("PYTHONPATH", None)
    wheels = tuple(sorted(str(path) for path in wheelhouse.glob("*.whl")))
    if not wheels:
        raise RuntimeError(f"wheelhouse contains no wheels: {wheelhouse}")
    subprocess.run(
        (str(python), "-m", "pip", "install", "-q", "--upgrade", "pip"),
        env=clean_environment,
        check=True,
    )
    subprocess.run(
        (str(python), "-m", "pip", "install", "-q", *wheels),
        env=clean_environment,
        check=True,
    )
    check = subprocess.run(
        (str(python), "-m", "pip", "check"),
        text=True,
        capture_output=True,
        env=clean_environment,
        check=True,
    )
    probe = (
        "import importlib,json;"
        f"m={REQUIRED_NATIVE_MODULES!r};"
        "print(json.dumps({x:importlib.import_module(x).__file__ for x in m},sort_keys=True))"
    )
    native = json.loads(
        subprocess.check_output((str(python), "-c", probe), text=True, env=clean_environment)
    )
    runtime_path = output / "runtime-manifest.json"
    subprocess.run(
        (str(python), "-m", "matrix_core.runtime_manifest", "--output", str(runtime_path)),
        env=clean_environment,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    runtime = json.loads(runtime_path.read_text())
    payload = {
        "schema": "matrix.clean_wheelhouse_install.v1",
        "status": "PASS",
        "wheel_count": len(wheels),
        "pip_check": check.stdout.strip(),
        "native_modules": native,
        "runtime": runtime,
    }
    (output / "qualification.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
