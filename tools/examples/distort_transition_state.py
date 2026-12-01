#!/usr/bin/env python3
"""Explicitly lower TS symmetry along a non-total imaginary normal mode."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np

from matrix_chem import (
    SymmetryThresholds,
    analyze_molecular_symmetry,
    kabsch_align,
    read_enriched_xyz,
    read_oracle_transition_state_geometry_contract,
)
from matrix_core import atomic_json_write
from matrix_gaussian import (
    hessian_input_from_gaussian_log,
    read_gaussian_log_geometry,
    read_gaussian_log_normal_modes,
)
from matrix_link import assign_mode_irreps_by_overlap, distort_index_two_transition_state
from matrix_oracle import materialize_optimization_chart_artifact
from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_smith import write_gicforge_build_sections


POINT_GROUP_RE = re.compile(r"Full point group\s+(\S+)", flags=re.IGNORECASE)
SCHEMA = "matrix.link.explicit_ts_symmetry_lowering.v2"
SOURCE_GEOMETRY_RMS_TOLERANCE_ANGSTROM = 5.0e-6


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency-log", type=Path, required=True)
    parser.add_argument(
        "--source-xyzin",
        type=Path,
        required=True,
        help=(
            "Symmetric TS artifact owning the frozen ORACLE reaction kernel; "
            "the distorted chart inherits this contract."
        ),
    )
    parser.add_argument("--maximum-atom-displacement-angstrom", type=float, required=True)
    parser.add_argument("--direction", choices=("plus", "minus"), default="plus")
    parser.add_argument(
        "--output-xyzin",
        type=Path,
        required=True,
        help="Self-contained distorted C1 TS artifact with an anchored reactive SONIC chart.",
    )
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument(
        "--allow-symmetry-lowering",
        action="store_true",
        help="Required explicit consent; without this flag no geometry is written.",
    )
    args = parser.parse_args(argv)
    log_path = args.frequency_log.expanduser().resolve()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    point_groups = POINT_GROUP_RE.findall(text)
    if not point_groups:
        raise RuntimeError("frequency log has no full point-group declaration")
    geometry = read_gaussian_log_geometry(log_path)
    source_xyzin = args.source_xyzin.expanduser().resolve()
    source_geometry = read_enriched_xyz(source_xyzin)
    source_contract = read_oracle_transition_state_geometry_contract(source_xyzin)
    if tuple(source_geometry.atoms) != tuple(geometry.atoms):
        raise RuntimeError("source xyzin and exact frequency log have different atom orders")
    aligned_source = kabsch_align(
        np.asarray(source_geometry.coordinates_angstrom, dtype=float),
        np.asarray(geometry.coordinates_angstrom, dtype=float),
    )
    source_geometry_rms = float(
        np.sqrt(
            np.mean(
                (
                    aligned_source
                    - np.asarray(geometry.coordinates_angstrom, dtype=float)
                )
                ** 2
            )
        )
    )
    if source_geometry_rms > SOURCE_GEOMETRY_RMS_TOLERANCE_ANGSTROM:
        raise RuntimeError(
            "source xyzin does not describe the exact symmetric TS geometry: "
            f"aligned RMS={source_geometry_rms:.6g} angstrom"
        )
    printed_modes = read_gaussian_log_normal_modes(log_path)
    hessian = hessian_input_from_gaussian_log(log_path)
    exact_modes = cartesian_normal_modes_from_hessian(
        hessian.cartesian_hessian,
        hessian.masses_amu,
        hessian.cartesian_coordinates_bohr,
        source=f"exact Cartesian Hessian from {log_path}",
    )
    exact_irreps, mode_overlaps = assign_mode_irreps_by_overlap(
        exact_modes.cartesian_directions,
        printed_modes.modes.reshape(exact_modes.cartesian_directions.shape),
        printed_modes.irreps,
    )
    distortion = distort_index_two_transition_state(
        geometry,
        frequencies_cm=exact_modes.frequencies_cm,
        normal_modes=exact_modes.cartesian_directions.reshape(
            (exact_modes.frequencies_cm.size, -1)
        ),
        irreps=exact_irreps,
        point_group=point_groups[-1],
        maximum_atom_displacement_angstrom=args.maximum_atom_displacement_angstrom,
        direction=1 if args.direction == "plus" else -1,
        allow_symmetry_lowering=args.allow_symmetry_lowering,
    )
    thresholds = SymmetryThresholds()
    detected = analyze_molecular_symmetry(
        distortion.geometry,
        distance_tolerance=thresholds.distance_angstrom,
        inertia_tolerance=thresholds.inertia_relative,
        max_rotation_order=thresholds.max_rotation_order,
    )
    output_xyzin = args.output_xyzin.expanduser().resolve()
    materialize_optimization_chart_artifact(
        source_xyzin,
        output_xyzin,
        distortion.geometry.atoms,
        distortion.geometry.coordinates_angstrom,
        task_regime="TRANSITION_STATE",
    )
    definition = write_gicforge_build_sections(
        output_xyzin,
        symmetrize=True,
        fragment_context="transition_state",
    )
    distorted_contract = read_oracle_transition_state_geometry_contract(output_xyzin)
    source_kernel = tuple((edge.atoms, edge.role) for edge in source_contract.reaction_kernel)
    distorted_kernel = tuple(
        (edge.atoms, edge.role) for edge in distorted_contract.reaction_kernel
    )
    if distorted_kernel != source_kernel:
        raise RuntimeError("distorted TS reaction kernel differs from its symmetric source")
    payload = {
        "schema": SCHEMA,
        "explicit_symmetry_lowering": True,
        "source_frequency_log": str(log_path),
        "source_frequency_log_sha256": _sha256(log_path),
        "source_xyzin": str(source_xyzin),
        "source_xyzin_sha256": _sha256(source_xyzin),
        "source_geometry_aligned_rms_angstrom": source_geometry_rms,
        "reaction_kernel": [
            {"atoms": list(atoms), "role": role} for atoms, role in distorted_kernel
        ],
        "source_point_group": distortion.point_group,
        "detected_distorted_point_group": detected.point_group,
        "mode_index": distortion.mode_index,
        "frequency_cm-1": distortion.frequency_cm,
        "irrep": distortion.irrep,
        "mode_source": "full_precision_cartesian_hessian_diagonalization",
        "printed_mode_assignment_overlap": float(
            mode_overlaps[distortion.mode_index - 1]
        ),
        "direction": distortion.direction,
        "maximum_atom_displacement_angstrom": (
            distortion.maximum_atom_displacement_angstrom
        ),
        "output_xyzin": str(output_xyzin),
        "output_xyzin_sha256": _sha256(output_xyzin),
        "output_sonic_rank": definition.rank,
        "output_sonic_target_rank": definition.target_rank,
        "output_sonic_gics": [gic.name for gic in definition.gics],
        "output_sonic_families": [gic.family for gic in definition.gics],
        "output_pseudobonds": [list(pair) for pair in definition.pseudo_bonds],
    }
    atomic_json_write(args.output_report.expanduser().resolve(), payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
