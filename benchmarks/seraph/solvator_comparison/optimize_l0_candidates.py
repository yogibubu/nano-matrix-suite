"""Optimize the L0-selected SERAPH candidates without a low-level preoptimization."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(
    os.environ.get("MATRIX_ROOT", Path(__file__).resolve().parents[3])
).expanduser().resolve()
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_chem.topology.covalent_radii import covalent_radius  # noqa: E402
from matrix_chem.topology.elements import atomic_number  # noqa: E402
from matrix_cypher import conformer_rmsd  # noqa: E402
from matrix_core import calculation_execution_directive  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    read_gaussian_log_geometry,
    read_gaussian_point_result,
    run_gaussian_job,
    write_gaussian_point_input,
)
from matrix_sentinel import (  # noqa: E402
    InteractionOrientationSite,
    interaction_orientation_signature,
    molecular_integrity_report,
    orientation_migration,
)


INITIAL_HESSIAN = calculation_execution_directive(
    "gaussian.initial_hessian.owner_selected.v1"
).keyword
L0_OPT_ROUTE = f"#p PBE1PBE/def2TZVP EmpiricalDispersion=GD3BJ Opt={INITIAL_HESSIAN}"
L0_RIGID_OPT_ROUTE = (
    "#p PBE1PBE/def2TZVP EmpiricalDispersion=GD3BJ "
    f"Opt=(ModRedundant,{INITIAL_HESSIAN})"
)
HARTREE_TO_KCAL_MOL = 627.5094740631


def _prepare(
    record: dict[str, object],
    output: Path,
    *,
    memory_gb: int,
    threads: int,
    freeze_solute: bool = False,
) -> dict[str, object]:
    water_count = int(record["water_count"])
    candidate = int(record["candidate"])
    elements, coordinates, _comment = read_xyz_atoms_coords(
        Path(str(record["source_xyz"]))
    )
    orientation_model = record.get("interaction_orientation_model")
    solvent_groups = ()
    if isinstance(orientation_model, dict):
        solvent_groups = tuple(
            tuple(int(index) for index in group)
            for group in orientation_model.get("probe_atom_groups", ())
            if group
        )
    solvent_atoms = {index for group in solvent_groups for index in group}
    # Microsolvation keeps the reference solute rigid in both gas and
    # condensed profiles; only explicit solvent coordinates are relaxed.
    solute_atoms = tuple(
        index for index in range(len(elements)) if index not in solvent_atoms
    )
    modredundant_lines = (
        tuple(f"{index + 1} X F" for index in solute_atoms)
        if freeze_solute
        else ()
    )
    workdir = output / f"{water_count}w" / f"candidate{candidate:03d}"
    checkpoint = workdir / "l0_opt.chk"
    input_path = write_gaussian_point_input(
        workdir / "gauin.gjf",
        tuple(elements),
        coordinates,
        route=L0_RIGID_OPT_ROUTE if freeze_solute else L0_OPT_ROUTE,
        title=f"SERAPH L0 optimization: {water_count} waters, candidate {candidate}",
        link0=(
            f"%chk={checkpoint.name}",
            f"%mem={memory_gb}GB",
            f"%nprocshared={threads}",
        ),
        modredundant_lines=modredundant_lines,
        ensure_force=False,
    )
    return {
        "water_count": water_count,
        "candidate": candidate,
        "source_xyz": str(record["source_xyz"]),
        "l0_screen_energy_hartree": float(record["l0_single_point_energy_hartree"]),
        "l0_screen_rank": int(record["l0_energy_rank"]),
        "workdir": str(workdir),
        "input": str(input_path),
        "l0_optimization_checkpoint": str(checkpoint),
        "l0_initial_hessian": INITIAL_HESSIAN,
        "geometry_policy": (
            "microsolvation_fixed_solute_relax_solvent"
            if freeze_solute
            else "fully_relaxed"
        ),
        "frozen_solute_atoms_one_based": [index + 1 for index in solute_atoms]
        if freeze_solute
        else [],
        "interaction_orientation_signature": record.get(
            "interaction_orientation_signature", "not-configured"
        ),
        "interaction_orientation_model": record.get(
            "interaction_orientation_model"
        ),
    }


def _write_xyz(path: Path, atoms: tuple[str, ...], coordinates) -> None:
    lines = [str(len(atoms)), "SERAPH L0 optimized geometry"]
    lines.extend(
        f"{atom:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for atom, xyz in zip(atoms, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run(
    record: dict[str, object],
    *,
    executable: str,
    timeout: float,
) -> dict[str, object]:
    result = dict(record)
    workdir = Path(str(record["workdir"]))
    log_path = workdir / "gauin.log"
    started = time.perf_counter()
    if not log_path.exists():
        run = run_gaussian_job(
            workdir,
            executable=executable,
            input_path=Path(str(record["input"])),
            timeout=timeout,
        )
        if run.success is not True:
            result["status"] = "failed"
            result["message"] = run.message
            result["wall_seconds"] = time.perf_counter() - started
            return result
    try:
        point = read_gaussian_point_result(log_path, require_gradient=False)
        geometry = read_gaussian_log_geometry(log_path)
    except (OSError, ValueError) as exc:
        result["status"] = "failed"
        result["message"] = str(exc)
        result["wall_seconds"] = time.perf_counter() - started
        return result
    if not point.normal_termination:
        result["status"] = "failed"
        result["message"] = "Gaussian did not terminate normally"
        result["wall_seconds"] = time.perf_counter() - started
        return result
    xyz_path = workdir / "optimized.xyz"
    _write_xyz(
        xyz_path,
        tuple(geometry.atoms),
        geometry.coordinates_angstrom,
    )
    initial_atoms, initial_coordinates, _comment = read_xyz_atoms_coords(
        Path(str(record["source_xyz"]))
    )
    model = record.get("interaction_orientation_model")
    if isinstance(model, dict) and isinstance(model.get("sites"), list):
        sites = tuple(
            InteractionOrientationSite.from_mapping(item)
            for item in model["sites"]
            if isinstance(item, dict)
        )
        probe_groups = tuple(
            tuple(int(index) for index in group)
            for group in model.get("probe_atom_groups", ())
        )
        final_signature = interaction_orientation_signature(
            geometry.coordinates_angstrom,
            sites,
            probe_groups,
        )
    else:
        probe_groups = ()
        final_signature = "not-configured"
    initial_signature = str(
        record.get("interaction_orientation_signature", "not-configured")
    )
    migration = orientation_migration(initial_signature, final_signature)
    solvent_atoms = {index for group in probe_groups for index in group}
    solute_group = tuple(
        index for index in range(len(initial_atoms)) if index not in solvent_atoms
    )
    fragment_groups = tuple(
        group for group in (solute_group, *probe_groups) if group
    )
    required_bonds = _reference_fragment_bonds(
        tuple(initial_atoms),
        np.asarray(initial_coordinates, dtype=float),
        fragment_groups,
    )
    integrity = molecular_integrity_report(
        tuple(initial_atoms),
        initial_coordinates,
        geometry.coordinates_angstrom,
        required_bonds,
        fragment_atom_groups=fragment_groups,
    )
    result.update(
        {
            "status": (
                "completed"
                if integrity.valid
                else "invalid-molecular-integrity"
            ),
            "l0_optimized_energy_hartree": float(point.energy_hartree),
            "optimized_xyz": str(xyz_path),
            "atoms": list(geometry.atoms),
            "coordinates_angstrom": np.asarray(
                geometry.coordinates_angstrom, dtype=float
            ).tolist(),
            "wall_seconds": time.perf_counter() - started,
            "initial_interaction_orientation_signature": initial_signature,
            "final_interaction_orientation_signature": final_signature,
            "interaction_orientation_migration": migration.status,
            "molecular_integrity": {
                "valid": integrity.valid,
                "broken_bonds": list(integrity.broken_bonds),
                "compressed_bonds": list(integrity.compressed_bonds),
                "unexpected_interfragment_bonds": list(
                    integrity.unexpected_interfragment_bonds
                ),
            },
        }
    )
    return result


def _reference_fragment_bonds(
    elements: tuple[str, ...],
    coordinates: np.ndarray,
    fragment_groups: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, int], ...]:
    bonds = []
    for group in fragment_groups:
        for position, left in enumerate(group):
            left_radius = covalent_radius(atomic_number(elements[left]) or 0) or 0.75
            for right in group[:position]:
                right_radius = covalent_radius(atomic_number(elements[right]) or 0) or 0.75
                if np.linalg.norm(coordinates[left] - coordinates[right]) <= 1.22 * (
                    left_radius + right_radius
                ):
                    bonds.append(tuple(sorted((left, right))))
    return tuple(sorted(set(bonds)))


def _select_distinct_for_l1(
    records: list[dict[str, object]],
    *,
    water_count: int,
    rmsd_threshold_angstrom: float,
    energy_window_kcal_mol: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Collapse equivalent L0 minima, then apply the L1 energy window."""

    if (
        not np.isfinite(rmsd_threshold_angstrom)
        or rmsd_threshold_angstrom <= 0.0
    ):
        raise ValueError("distinct-minimum RMSD threshold must be positive")
    if (
        not np.isfinite(energy_window_kcal_mol)
        or energy_window_kcal_mol < 0.0
    ):
        raise ValueError("L1 energy window must be finite and non-negative")
    ordered = sorted(
        records,
        key=lambda record: float(record["l0_optimized_energy_hartree"]),
    )
    if not ordered:
        return [], []
    atom_count = len(ordered[0]["coordinates_angstrom"])
    solvent_atom_count = 3 * water_count
    solute_atom_count = atom_count - solvent_atom_count
    if solute_atom_count <= 0:
        raise ValueError("optimized hydrate has no identifiable solute atoms")
    atom_indices = list(range(1, atom_count + 1))
    water_fragments = [
        list(range(solute_atom_count + 3 * index + 1, solute_atom_count + 3 * index + 4))
        for index in range(water_count)
    ]
    water_hydrogen_groups = [
        [fragment[1], fragment[2]] for fragment in water_fragments
    ]
    equivalent_fragment_groups = (
        [water_fragments] if len(water_fragments) > 1 else []
    )
    representatives: list[dict[str, object]] = []
    for record in ordered:
        family = next(
            (
                index
                for index, representative in enumerate(representatives)
                if conformer_rmsd(
                    representative,
                    record,
                    atom_indices=atom_indices,
                    equivalent_atom_groups=water_hydrogen_groups,
                    equivalent_fragment_groups=equivalent_fragment_groups,
                    index_base=1,
                )
                <= rmsd_threshold_angstrom
            ),
            None,
        )
        if family is None:
            family = len(representatives)
            representatives.append(record)
        representative = representatives[family]
        record["l0_structural_family"] = family + 1
        record["l0_family_representative_candidate"] = int(
            representative["candidate"]
        )
        record["l0_distinct_minimum"] = record is representative

    minimum = float(representatives[0]["l0_optimized_energy_hartree"])
    selected = []
    for rank, record in enumerate(representatives, start=1):
        relative = (
            float(record["l0_optimized_energy_hartree"]) - minimum
        ) * HARTREE_TO_KCAL_MOL
        record["l0_distinct_rank"] = rank
        record["l0_distinct_relative_energy_kcal_mol"] = relative
        record["selected_for_l1_prerequisites"] = (
            relative <= energy_window_kcal_mol
        )
        if record["selected_for_l1_prerequisites"]:
            selected.append(record)
    return representatives, selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("screening_results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", default="gdv")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads-per-job", type=int, default=4)
    parser.add_argument("--memory-gb-per-job", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=float, default=43200.0)
    parser.add_argument(
        "--freeze-solute",
        action="store_true",
        help="freeze solute coordinates for a rigid-solute L0 stage",
    )
    parser.add_argument(
        "--distinct-rmsd-threshold-angstrom", type=float, default=0.25
    )
    parser.add_argument(
        "--l1-energy-window-kcal-mol", type=float, default=5.0
    )
    args = parser.parse_args()
    payload = json.loads(
        args.screening_results.expanduser().resolve().read_text(encoding="utf-8")
    )
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    prepared = [
        _prepare(
            {**record, "water_count": composition["water_count"]},
            output,
            memory_gb=args.memory_gb_per_job,
            threads=args.threads_per_job,
            freeze_solute=args.freeze_solute,
        )
        for composition in payload["compositions"]
        for record in composition["selected_candidates"]
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        evaluated = list(
            executor.map(
                lambda record: _run(
                    record,
                    executable=args.executable,
                    timeout=args.timeout_seconds,
                ),
                prepared,
            )
        )
    by_water: dict[int, list[dict[str, object]]] = {}
    for record in evaluated:
        by_water.setdefault(int(record["water_count"]), []).append(record)
    compositions = []
    for water_count in sorted(by_water):
        records = by_water[water_count]
        successful = [
            record
            for record in records
            if record.get("status") == "completed"
        ]
        successful.sort(
            key=lambda record: float(record["l0_optimized_energy_hartree"])
        )
        if successful:
            minimum = float(successful[0]["l0_optimized_energy_hartree"])
            for rank, record in enumerate(successful, start=1):
                record["l0_optimized_rank"] = rank
                record["l0_optimized_relative_energy_kcal_mol"] = (
                    float(record["l0_optimized_energy_hartree"]) - minimum
                ) * HARTREE_TO_KCAL_MOL
        distinct, selected_for_l1 = _select_distinct_for_l1(
            successful,
            water_count=water_count,
            rmsd_threshold_angstrom=args.distinct_rmsd_threshold_angstrom,
            energy_window_kcal_mol=args.l1_energy_window_kcal_mol,
        )
        compositions.append(
            {
                "water_count": water_count,
                "optimized_candidates": records,
                "distinct_minima": [
                    int(record["candidate"]) for record in distinct
                ],
                "distinct_minimum_count": len(distinct),
                "l1_energy_window_kcal_mol": args.l1_energy_window_kcal_mol,
                "l0_frequency_gvpt2_queue": [
                    {
                        "candidate": record["candidate"],
                        "source_xyz": record["optimized_xyz"],
                        "l0_relative_energy_kcal_mol": record[
                            "l0_distinct_relative_energy_kcal_mol"
                        ],
                        "harmonic_method": "B3LYP-D3BJ/6-31+G*",
                        "gvpt2_method": "B3LYP-D3BJ/6-31+G*",
                        "l1_after_prerequisites": "revDSD-PBEP86-D3BJ/3F12-",
                        "post_optimization": {
                            "level": "PL1",
                            "owner": "ORACLE",
                            "procedure": "refine_l1_geometry",
                            "input": "ORACLE-enriched L1 geometry",
                            "layers": [
                                "core-valence",
                                "BL1 conjugation",
                                "PL1 selected-pair hydrogen bonds",
                            ],
                        },
                    }
                    for record in selected_for_l1
                ],
            }
        )
    result = {
        "schema": "matrix.seraph.l0_optimization.v1",
        "source": str(args.screening_results.expanduser().resolve()),
        "route": L0_OPT_ROUTE,
        "gfnff_geometry_optimization": False,
        "microsolvation_geometry_policy": {
            "solute": "frozen_reference_geometry",
            "explicit_solvent": "relaxed_at_L0",
            "profiles": ["gas-phase", "first-shell-cpcm"],
            "pareto_policy": (
                "optimize_every_retained_Pareto_medoid; recompute descriptors "
                "after L0 and retain the nondominated union with the pre-L0 front"
            ),
        },
        "unified_refinement_ladder": [
            {
                "stage": "ga-zaff-fast",
                "selection": "CYPHER medoids plus complete Pareto front",
            },
            {
                "stage": "zaff-fast-medoid-relaxation",
                "selection": "Pareto-preserving",
            },
            {
                "stage": "l0-single-point",
                "selection": "adaptive validated threshold",
            },
            {
                "stage": "l0-optimization",
                "solute_geometry": "frozen",
                "selection": "adaptive threshold plus nondominated union",
            },
            {
                "stage": "l1-single-point",
                "selection": "new energy threshold at level change",
            },
            {
                "stage": "l1-optimization-rigid-solute",
                "solute_geometry": "frozen",
                "selection": "remove equivalent structures after optimization",
                "maximum_candidates": 3,
            },
            {
                "stage": "l1-optimization-full",
                "solute_geometry": "relaxed",
                "selection": "remove equivalent structures; final level threshold",
                "maximum_candidates": 3,
            },
        ],
        "distinct_minimum_definition": {
            "metric": "permutation-aware all-atom RMSD",
            "rmsd_threshold_angstrom": args.distinct_rmsd_threshold_angstrom,
            "equivalent_fragments": "water molecules",
            "equivalent_atoms": "the two hydrogens within each water molecule",
        },
        "l1_selection": {
            "ordering": (
                "after L0 structural deduplication and energy window, then "
                "positive-frequency validation and L0 GVPT2"
            ),
            "energy_window_kcal_mol": args.l1_energy_window_kcal_mol,
            "requires_all_positive_l0_frequencies": True,
            "requires_completed_l0_gvpt2": True,
        },
        "pl1_refinement": {
            "apply_after": "completed L1 geometry optimization",
            "owner": "ORACLE",
            "procedure": "matrix_oracle.refine_l1_geometry",
            "electronic_structure_optimization": False,
        },
        "compositions": compositions,
    }
    path = output / "l0_optimization_results.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
