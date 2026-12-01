#!/usr/bin/env python3
"""Run pytest inside coverage, forwarding pytest arguments and failure status."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys


def main(argv: list[str] | None = None) -> int:
    if importlib.util.find_spec("coverage") is None:
        print("coverage package unavailable; install coverage in the test environment", file=sys.stderr)
        return 2
    arguments = sys.argv[1:] if argv is None else argv
    # Qt plugins compile virtual ``shibokensupport/*.py`` names relative to
    # cwd. Include real checkout entries, rather than treating those names as
    # source files or hiding coverage's missing-source errors at report time.
    patterns = []
    for path in sorted(Path.cwd().resolve().iterdir()):
        if path.is_dir() and not path.name.startswith("."):
            patterns.append(str(path / "**" / "*.py"))
        elif path.is_file() and path.suffix == ".py":
            patterns.append(str(path))
    if not patterns:
        print("no Python source entries in the current working directory", file=sys.stderr)
        return 2
    include = ",".join(patterns)
    result = subprocess.run(
        [sys.executable, "-m", "coverage", "run", "--include=" + include, "-m", "pytest", *arguments], check=False,
    )
    report = subprocess.run([sys.executable, "-m", "coverage", "report", "--show-missing"], check=False)
    return result.returncode if result.returncode else report.returncode


if __name__ == "__main__":
    raise SystemExit(main())
