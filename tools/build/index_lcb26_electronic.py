#!/usr/bin/env python3
"""Build the canonical LCB26 JSON/SQLite query index through MATRIX-LINK."""

from __future__ import annotations

import argparse
from pathlib import Path

from matrix_link import build_lcb26_index


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the canonical MATRIX-LINK LCB26 query index"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Accepted only when it is the canonical <root>/enriched/lcb26.sqlite path",
    )
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    canonical_output = root / "enriched" / "lcb26.sqlite"
    if args.output is not None and args.output.expanduser().resolve() != canonical_output:
        parser.error(
            "custom LCB26 index outputs are not supported; MATRIX-LINK owns the "
            f"canonical index at {canonical_output}"
        )
    payload = build_lcb26_index(root)
    print(f"INDEXED {payload['record_count']} records into {canonical_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
