#!/usr/bin/env python3
"""Build a deterministic QM manifest for the general NCI fitting protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matrix_chem import NONCOVALENT_INTERACTION_KINDS, build_noncovalent_job_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("system_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--kind", action="append", choices=NONCOVALENT_INTERACTION_KINDS)
    parser.add_argument("--high-level-stride", type=int, default=8)
    args = parser.parse_args()
    manifest = build_noncovalent_job_manifest(
        system_id=args.system_id,
        kinds=args.kind,
        high_level_stride=args.high_level_stride,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest['job_count']} jobs to {args.output}")


if __name__ == "__main__":
    main()
