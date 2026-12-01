#!/usr/bin/env python3
"""Regenerate the versioned ORACLE topology golden corpus intentionally."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matrix_chem import (
    preprocess_to_enriched_xyz,
    topology_snapshot_document,
    topology_snapshot_from_xyzin,
)


def regenerate(
    root: Path,
    registry: Path,
    *,
    case_ids: frozenset[str] = frozenset(),
) -> dict:
    previous = json.loads(registry.read_text(encoding="utf-8"))
    decimals = int(previous["rounding_decimals"])
    numeric_tolerance = float(previous.get("numeric_tolerance", 5.0e-6))
    selected = int(previous["selected_ring_relations"])
    entries = []
    with TemporaryDirectory(prefix="matrix-topology-golden-") as directory:
        temporary = Path(directory)
        for old in previous["entries"]:
            if case_ids and str(old["id"]) not in case_ids:
                entries.append(old)
                continue
            source_text = str(old["source"])
            source = root / source_text
            xyzin = temporary / f"{old['id']}.xyzin"
            # The topology golden freezes the imported molecular graph before
            # an optional quasi-symmetry projection changes bond lengths.
            preprocess_to_enriched_xyz(
                source,
                xyzin,
                cartesian_symmetrization="inspect",
            )
            entries.append(
                topology_snapshot_from_xyzin(
                    xyzin,
                    case_id=str(old["id"]),
                    source=source_text,
                    rounding_decimals=decimals,
                    selected_ring_relations=selected,
                )
            )
    return topology_snapshot_document(
        tuple(entries),
        rounding_decimals=decimals,
        numeric_tolerance=numeric_tolerance,
        selected_ring_relations=selected,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="regenerate only the named case (repeatable)",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    registry = root / "tests/fixtures/golden_corpus/matrix_topology_snapshots.json"
    payload = regenerate(root, registry, case_ids=frozenset(args.case))
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.write:
        registry.write_text(text, encoding="utf-8")
        print(registry)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
