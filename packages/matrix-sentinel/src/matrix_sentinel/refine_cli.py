from __future__ import annotations

import argparse
from pathlib import Path

from .refinement import (
    refine_conformer_archive_xtb,
    refine_exploration_archive_xtb,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refine a SENTINEL conformer archive with xTB")
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--request",
        type=Path,
        help="simulation-request.json; required when archive is an ensemble NPZ",
    )
    parser.add_argument("--executable", default="xtb")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-candidates", type=int, default=32)
    parser.add_argument("--energy-window-kcal-mol", type=float, default=15.0)
    parser.add_argument("--gfn", type=int, default=2)
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--rmsd-threshold-angstrom", type=float, default=0.25)
    args = parser.parse_args(argv)
    if args.archive.suffix.lower() == ".npz":
        if args.request is None:
            parser.error("--request is required for an exploration ensemble NPZ")
        output = refine_exploration_archive_xtb(
            args.archive,
            args.request,
            args.output_dir,
            executable=args.executable,
            workers=args.workers,
            timeout=args.timeout,
        )
    else:
        output = refine_conformer_archive_xtb(
            args.archive,
            args.output_dir,
            executable=args.executable,
            workers=args.workers,
            max_candidates=args.max_candidates,
            energy_window_kcal_mol=args.energy_window_kcal_mol,
            gfn=args.gfn,
            charge=args.charge,
            multiplicity=args.multiplicity,
            timeout=args.timeout,
            rmsd_threshold_angstrom=args.rmsd_threshold_angstrom,
        )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
