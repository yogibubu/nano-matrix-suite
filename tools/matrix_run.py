"""Hermetic source-tree fallback for the installed ``matrix`` command."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _add_repo_packages_to_path() -> None:
    # Keymaker may inherit an editable LINK-standalone installation.  Leaving
    # that tree on ``sys.path`` mixes its matrix-core with nano-MATRIX's
    # matrix-cli (and, in particular, gives incompatible QMScanBackend
    # signatures).  The source-tree launcher must be hermetic: remove the
    # stale standalone source roots before putting the current package set
    # first.
    sys.path[:] = [
        entry
        for entry in sys.path
        if "LINK-standalone" not in str(entry)
    ]
    for src in sorted((REPO_ROOT / "packages").glob("*/src")):
        text = str(src)
        if text not in sys.path:
            sys.path.insert(0, text)


def main(argv: list[str] | None = None) -> int:
    _add_repo_packages_to_path()
    from matrix_core.cli import main as matrix_main

    return matrix_main(argv, repo_root=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
