"""Command-line entry point for reproducible SERAPH construction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import read_xyz_atoms_coords

from .builder import (
    SeraphBuilder,
    SeraphRequest,
    SolventTemplate,
    load_conformer_library,
    load_xyz_template,
    resident_solvent_template,
    write_seraph_build,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matrix-seraph",
        description="Build an explicit-solvent environment with SERAPH.",
    )
    parser.add_argument("solute")
    parser.add_argument("solvent")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--count", type=int)
    target.add_argument("--radius", type=float)
    parser.add_argument(
        "--mode",
        choices=("growth", "stochastic", "carving", "hybrid"),
        default="growth",
    )
    parser.add_argument(
        "--bulk-solvent",
        help="multi-frame XYZ containing one solvent molecule per frame for top-down modes",
    )
    parser.add_argument("--droplet", action="store_true")
    parser.add_argument("--quality", choices=("quick", "normal", "complete"), default="normal")
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--print-level", choices=("low", "normal", "high"), default="normal")
    parser.add_argument("--electrostatic-cutoff", type=float, default=12.0)
    parser.add_argument("--wall-factor", type=float, default=1.0)
    parser.add_argument("--wall-growth-factor", type=float, default=1.08)
    parser.add_argument("--maximum-wall-expansions", type=int, default=12)
    parser.add_argument("--candidates-per-step", type=int)
    parser.add_argument(
        "--placement-policy",
        choices=("auto", "haar", "charge-guided"),
        default="auto",
    )
    parser.add_argument("--guided-candidate-fraction", type=float, default=0.5)
    parser.add_argument("--maximum-trajectory-frames", type=int, default=64)
    parser.add_argument(
        "--compute-backend",
        choices=("auto", "cpu", "gpu", "mps", "cuda"),
        default="auto",
        help="candidate-scoring backend; GPU requests fall back safely to compiled CPU",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="compiled CPU workers (0 uses the machine/runtime default)",
    )
    parser.add_argument("--gpu-min-batch", type=int)
    parser.add_argument(
        "--no-mixed-precision",
        action="store_true",
        help="do not use Apple MPS float32 acceleration",
    )
    parser.add_argument(
        "--no-accelerator-validation",
        action="store_true",
        help="disable GPU comparison with the compiled float64 CPU reference",
    )
    parser.add_argument(
        "--electronic-backend",
        default="auto",
        help="nano-Matrix QM provider or external backend recorded for relaxation/handoff",
    )
    parser.add_argument("--fix-solute-atoms", default="")
    parser.add_argument("--solute-charges")
    parser.add_argument("--solvent-charges")
    parser.add_argument(
        "--solvent-conformers",
        help="SENTINEL-compatible JSON conformer library for a flexible solvent",
    )
    parser.add_argument("--conformer-temperature", type=float, default=298.15)
    parser.add_argument("--dielectric", type=float, default=78.3553)
    parser.add_argument("--vacuum-search", action="store_true")
    parser.add_argument("--mobile-solute", action="store_true")
    parser.add_argument("--stop-on-saturation", action="store_true")
    parser.add_argument("--coverage", type=float)
    parser.add_argument("--cavity-scale", type=float, default=0.92)
    parser.add_argument("--repair-first-shell", action="store_true")
    parser.add_argument("--seed", type=int, default=61453)
    parser.add_argument(
        "--checkpoint",
        help="atomic JSON checkpoint path for deterministic restart",
    )
    parser.add_argument("--checkpoint-interval", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume after validating every scientific input against --checkpoint",
    )
    parser.add_argument("--output", default="seraph-build")
    return parser


def _charges(path: str | None, count: int) -> np.ndarray:
    if not path:
        return np.zeros(count)
    record = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    values = record.get("cm5_charges_e", record) if isinstance(record, dict) else record
    result = np.asarray(values, dtype=float)
    if result.shape != (count,):
        raise ValueError(f"charge file contains {len(result)} values; expected {count}")
    return result


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    solute_elements, solute_coordinates, _comment = read_xyz_atoms_coords(args.solute)
    solvent_path = Path(args.solvent).expanduser()
    if solvent_path.is_file():
        solvent_elements, _solvent_coordinates, _comment = read_xyz_atoms_coords(
            solvent_path
        )
        solvent = load_xyz_template(
            solvent_path,
            charges_e=_charges(args.solvent_charges, len(solvent_elements)),
        )
    else:
        solvent = resident_solvent_template(args.solvent)
        solvent_elements = solvent.elements
        if args.solvent_charges:
            solvent = SolventTemplate(
                name=solvent.name,
                elements=solvent.elements,
                coordinates_angstrom=solvent.coordinates_angstrom,
                charges_e=_charges(args.solvent_charges, len(solvent_elements)),
                vdw_radii_angstrom=solvent.vdw_radii_angstrom,
                vdw_rmin_half_angstrom=solvent.vdw_rmin_half_angstrom,
                vdw_epsilon_kcal_per_mol=solvent.vdw_epsilon_kcal_per_mol,
                charge_widths_angstrom=solvent.charge_widths_angstrom,
                source=f"{solvent.source}; user CM5 override",
            )
    if args.solvent_conformers:
        solvent = load_conformer_library(
            args.solvent_conformers,
            solvent,
            temperature_kelvin=float(args.conformer_temperature),
        )
    bulk = (
        _read_bulk_xyz(args.bulk_solvent, len(solvent_elements))
        if args.bulk_solvent
        else None
    )
    request = SeraphRequest(
        solute_elements=tuple(solute_elements),
        solute_coordinates_angstrom=solute_coordinates,
        solute_charges_e=_charges(args.solute_charges, len(solute_elements)),
        solvent=solvent,
        target_count=args.count,
        target_radius_angstrom=args.radius,
        mode=args.mode,
        droplet=bool(args.droplet),
        fixed_solute=not args.mobile_solute,
        vacuum_search=bool(args.vacuum_search),
        dielectric=float(args.dielectric),
        use_electrostatics=True,
        seed=int(args.seed),
        randomize=bool(args.randomize),
        quality=str(args.quality),
        print_level=str(args.print_level),
        electrostatic_cutoff_angstrom=float(args.electrostatic_cutoff),
        wall_factor=float(args.wall_factor),
        wall_growth_factor=float(args.wall_growth_factor),
        maximum_wall_expansions=int(args.maximum_wall_expansions),
        candidates_per_step=args.candidates_per_step,
        placement_policy=str(args.placement_policy),
        guided_candidate_fraction=float(args.guided_candidate_fraction),
        maximum_trajectory_frames=int(args.maximum_trajectory_frames),
        compute_backend=str(args.compute_backend),
        workers=int(args.workers),
        gpu_min_batch=args.gpu_min_batch,
        allow_mixed_precision=not args.no_mixed_precision,
        validate_accelerator=not args.no_accelerator_validation,
        electronic_backend=str(args.electronic_backend),
        fixed_solute_indices=tuple(
            int(value)
            for value in str(args.fix_solute_atoms).split(",")
            if value.strip()
        ),
        stop_on_saturation=bool(args.stop_on_saturation),
        surface_coverage_target=args.coverage,
        prebuilt_solvent_coordinates_angstrom=bulk,
        cavity_scale=float(args.cavity_scale),
        repair_first_shell=bool(args.repair_first_shell),
        checkpoint_path=str(args.checkpoint or ""),
        checkpoint_interval=int(args.checkpoint_interval),
        resume=bool(args.resume),
    )
    def progress(record):
        if args.print_level == "high" or (
            args.print_level == "normal"
            and (record["current"] == 1 or record["current"] % 10 == 0)
        ):
            print(
                f"SERAPH {record['current']}/{record['target']} "
                f"Einter={record['interaction_kcal_per_mol']:.6f} kcal/mol "
                f"R={record['cluster_radius_angstrom']:.3f} A"
            )

    paths = write_seraph_build(
        SeraphBuilder(
            request,
            progress=None if args.print_level == "low" else progress,
        ).build(),
        args.output,
    )
    print(json.dumps(paths, indent=2, sort_keys=True))
    return 0


def _read_bulk_xyz(path: str, atoms_per_molecule: int) -> np.ndarray:
    """Read a conventional XYZ bulk snapshot and split it into rigid molecules."""

    _elements, coordinates, _comment = read_xyz_atoms_coords(path)
    if len(coordinates) % atoms_per_molecule:
        raise ValueError(
            "bulk-solvent atom count is not divisible by the solvent template size"
        )
    return np.asarray(coordinates, dtype=float).reshape(-1, atoms_per_molecule, 3)


if __name__ == "__main__":
    raise SystemExit(main())
