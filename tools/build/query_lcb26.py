#!/usr/bin/env python3
"""Query the unified LCB26 index by chemical identity and composition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matrix_link import query_lcb26, render_lcb26_query_png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--identifier")
    parser.add_argument("--name")
    parser.add_argument("--alias")
    parser.add_argument("--smiles")
    parser.add_argument("--formula")
    parser.add_argument("--dataset")
    parser.add_argument("--level", dest="electronic_level")
    parser.add_argument("--ring-count", type=int)
    parser.add_argument("--atom-count", type=int)
    parser.add_argument("--heavy-atom-count", type=int)
    parser.add_argument("--charge", type=int)
    parser.add_argument("--multiplicity", type=int)
    parser.add_argument("--open-shell", action="store_true")
    parser.add_argument("--element", action="append", default=[], metavar="SYMBOL[=COUNT]")
    parser.add_argument("--contains")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--image", type=Path, help="write a PNG contact sheet for the results")
    args = parser.parse_args()
    elements: list[str] = []
    element_counts: dict[str, int] = {}
    for value in args.element:
        if "=" in value:
            symbol, count = value.split("=", 1)
            element_counts[symbol] = int(count)
        else:
            elements.append(value)
    rows = query_lcb26(
        args.root,
        identifier=args.identifier,
        name=args.name,
        alias=args.alias,
        smiles=args.smiles,
        formula=args.formula,
        dataset=args.dataset,
        electronic_level=args.electronic_level,
        ring_count=args.ring_count,
        atom_count=args.atom_count,
        heavy_atom_count=args.heavy_atom_count,
        charge=args.charge,
        multiplicity=args.multiplicity,
        open_shell=True if args.open_shell else None,
        elements=elements,
        element_counts=element_counts,
        contains=args.contains,
        limit=args.limit,
    )
    print(json.dumps(list(rows), indent=2, sort_keys=True))
    if args.image is not None:
        print(render_lcb26_query_png(rows, args.image))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
