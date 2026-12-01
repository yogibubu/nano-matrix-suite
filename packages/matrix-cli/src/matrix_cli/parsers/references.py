"""References argument parsers for the MATRIX command suite."""

from __future__ import annotations

from pathlib import Path

def add_commands(sub, *, root: Path) -> None:
    reference_search = sub.add_parser(
        "multistructure-reference-search",
        help="Search the local semiexperimental geometry reference library",
    )
    reference_search.add_argument("--query-xyz", type=Path, required=True)
    reference_search.add_argument("--library-root", type=Path)
    reference_search.add_argument("--outdir", type=Path, required=True)
    reference_search.add_argument("--top-k", type=int, default=10)
    reference_search.add_argument("--ring-weight", type=float, default=0.25)
    reference_search.add_argument("--no-ring-comparison", action="store_true")
    reference_build = sub.add_parser(
        "multistructure-build-reference-geometry",
        help="Build a reference-assisted geometry from local semiexperimental fragments",
    )
    reference_build.add_argument("--query-xyz", type=Path, required=True)
    reference_build.add_argument("--library-root", type=Path)
    reference_build.add_argument("--outdir", type=Path, required=True)
    reference_build.add_argument("--top-library-matches", type=int, default=25)
    reference_build.add_argument("--max-fragment-matches", type=int, default=8)
    reference_build.add_argument("--min-fragment-support", type=int, default=1)
    reference_build.add_argument("--zeff-threshold", type=float, default=0.08)
    reference_build.add_argument("--apply-kind", action="append", default=[])
    reference_build.add_argument("--ring-weight", type=float, default=0.25)
    reference_build.add_argument("--no-ring-comparison", action="store_true")
