#!/usr/bin/env python3
"""Build the pinned vendored DiagLib backend used by MATRIX eigensolvers."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import subprocess


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    source = root / "third_party" / "diaglib"
    build = (args.build_dir or source / "build").resolve()
    configure = [
        "cmake",
        "-S",
        str(source),
        "-B",
        str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_PYTHON=ON",
        f"-DBUILD_TESTING={'ON' if args.test else 'OFF'}",
    ]
    if platform.system() == "Darwin":
        configure.append("-DBLA_VENDOR=Apple")
    if args.native:
        configure.append("-DDGL_NATIVE_ARCH=ON")
    subprocess.run(configure, check=True)
    command = ["cmake", "--build", str(build), "--config", "Release"]
    if args.jobs > 0:
        command.extend(("--parallel", str(args.jobs)))
    subprocess.run(command, check=True)
    if args.test:
        subprocess.run(
            ["ctest", "--test-dir", str(build), "--output-on-failure"], check=True
        )
    print(build / "src" / "c_interface")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
