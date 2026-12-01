"""Find the SPARKS source package for repository and compute-host commands."""

import sys
from pathlib import Path


def add_sparks_source() -> None:
    """Prefer the shared source tree; otherwise use the installed package."""
    scripts = Path(__file__).resolve().parent
    for candidate in (scripts.parent / "packages/matrix-sparks/src", scripts / "sparks-python"):
        if (candidate / "matrix_sparks").is_dir():
            sys.path.insert(0, str(candidate))
            return
