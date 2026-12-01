"""Run the checkout-only CI contract suite.

The full test tree also contains qualified-host and scientific-regression
tests whose reference data/backends are intentionally not part of a clean
source checkout.  This manifest keeps the mandatory portable gate explicit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "tools" / "ci_core_tests.txt"


def main() -> int:
    tests = [
        line.strip()
        for line in MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    missing = [path for path in tests if not (ROOT / path).is_file()]
    if missing:
        print("CI core manifest references missing files:", *missing, sep="\n", file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, "-m", "pytest", "-q", *tests], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
