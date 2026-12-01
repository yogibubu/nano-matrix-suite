#!/usr/bin/env python3
"""Build the audited saccharin MP2/def2-TZVP LCB26 harmonic record."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_chem import kabsch_align, kabsch_rotation, read_xyz
from matrix_link import align_cartesian_hessian_to_reference
from matrix_qm import cartesian_normal_modes_from_hessian, hessian_input_from_engine


SCHEMA = "matrix.lcb26.harmonic_record.v1"
ANGSTROM_PER_BOHR = 0.529177210903


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_starting_geometry(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    charge_line = next(
        index for index, line in enumerate(lines)
        if len(line.split()) == 2 and all(token.lstrip("+-").isdigit() for token in line.split())
    )
    atoms: list[str] = []
    coordinates: list[list[float]] = []
    for line in lines[charge_line + 1 :]:
        fields = line.split()
        if len(fields) < 4:
            if atoms:
                break
            continue
        try:
            xyz = [float(value) for value in fields[1:4]]
        except ValueError:
            break
        atoms.append(fields[0])
        coordinates.append(xyz)
    return tuple(atoms), np.asarray(coordinates, dtype=float)


def build_record(args: argparse.Namespace) -> dict:
    reference = read_xyz(args.lcb_geometry)
    starting_atoms, starting = _parse_starting_geometry(args.gjf)
    if starting_atoms != reference.atoms:
        raise ValueError("Gaussian input and LCB26 element ordering differ")
    start_error = float(np.max(np.abs(starting - reference.coordinates_angstrom)))
    if start_error > 1.0e-7:
        raise ValueError(f"Gaussian input is not the LCB26 geometry (max error {start_error:.3e} A)")

    hessian = hessian_input_from_engine("gdv", args.fchk)
    atomic_numbers = tuple(int(value) for value in hessian.atomic_numbers)
    from matrix_chem.topology.elements import atomic_number

    expected_numbers = tuple(atomic_number(atom) for atom in reference.atoms)
    if atomic_numbers != expected_numbers:
        raise ValueError("FCHK and LCB26 atom ordering differ")
    moving = np.asarray(hessian.cartesian_coordinates_bohr) * ANGSTROM_PER_BOHR
    fixed = np.asarray(reference.coordinates_angstrom)
    rotation = kabsch_rotation(moving, fixed)
    aligned = kabsch_align(moving, fixed)
    rotated_hessian = align_cartesian_hessian_to_reference(
        hessian.cartesian_hessian, moving, fixed
    )
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - fixed) ** 2, axis=1))))
    modes = cartesian_normal_modes_from_hessian(
        rotated_hessian,
        hessian.masses_amu,
        aligned / ANGSTROM_PER_BOHR,
        source="LCB26 saccharin MP2/def2-TZVP",
    )
    printed = np.asarray(hessian.harmonic_frequencies_cm, dtype=float)
    spectral_error = float(np.max(np.abs(modes.frequencies_cm - printed)))
    if spectral_error > 5.0e-3:
        raise ValueError(f"FCHK Hessian/printed-frequency mismatch {spectral_error:.3e} cm-1")
    return {
        "schema": SCHEMA,
        "identifier": "LCB26:PL2:saccharin:MP2-def2-TZVP-harmonic",
        "parent_identifier": "LCB26:PL2:saccharin",
        "purpose": "transferable LINK-XTB geometry and harmonic-Hessian correction",
        "target_quantity": "MP2/def2-TZVP harmonic force field; not experimental fundamentals",
        "electronic_structure": {
            "method": "MP2",
            "basis": "def2-TZVP",
            "environment": "gas phase",
            "optimization": "analytic gradient",
            "hessian": "analytic Cartesian",
            "charge": 0,
            "multiplicity": 1,
        },
        "atoms": list(reference.atoms),
        "atom_map": {
            "lcb26_to_mp2_one_based": list(range(1, len(reference.atoms) + 1)),
            "status": "CERTIFIED_IDENTITY",
            "evidence": "MP2 optimization started from the byte-order-equivalent LCB26 PPCS2 geometry",
            "starting_geometry_max_abs_error_angstrom": start_error,
        },
        "frame": {
            "stored_frame": "LCB26 PPCS2 Cartesian axes",
            "source_frame": "formatted-checkpoint Cartesian axes",
            "row_vector_rotation_source_to_stored": rotation.tolist(),
            "source_centroid_angstrom": np.mean(moving, axis=0).tolist(),
            "stored_reference_centroid_angstrom": np.mean(fixed, axis=0).tolist(),
            "proper_rotation_determinant": float(np.linalg.det(rotation)),
            "mp2_to_ppcs2_rmsd_angstrom": rmsd,
        },
        "mp2_optimized_coordinates_angstrom_in_lcb26_frame": aligned.tolist(),
        "masses_amu": np.asarray(hessian.masses_amu).tolist(),
        "cartesian_hessian": {
            "units": "hartree/bohr^2",
            "dimension": int(rotated_hessian.shape[0]),
            "values": rotated_hessian.tolist(),
        },
        "harmonic_frequencies_cm-1": printed.tolist(),
        "harmonic_validation": {
            "recomputed_max_abs_error_cm-1": spectral_error,
            "external_rank": int(modes.external_rank),
            "negative_modes_below_minus_10_cm-1": int(np.sum(printed < -10.0)),
            "lowest_mode_cm-1": float(printed[0]),
            "low_mode_policy": "retain in record; exclude explicitly from ordinary-mode XTB fitting",
        },
        "rotational_spectroscopy": {
            "mp2_equilibrium_constants_MHz": [1294.7715, 872.4407, 579.9110],
            "delta_B_vib_MHz": [-8.687, -4.493, -3.613],
            "delta_B_vib_convention": "B0 - Be",
            "delta_B_vib_level": "B3LYP/6-31G* anharmonic",
            "delta_B_vib_provenance_status": "NUMERIC_RESULT_RECOVERED_RAW_OUTPUT_MISSING",
            "experimental_parent_B0_MHz": [1298.4982, 871.2573, 579.46230],
            "experimental_one_sigma_MHz": [0.0044, 0.0029, 0.00020],
            "experimental_reference": {
                "doi": "10.1021/acs.jpca.8b12211",
                "citation": "Alonso et al., J. Phys. Chem. A 2019, 123, 2756-2761",
            },
        },
        "provenance": {
            "gjf_sha256": _sha256(args.gjf),
            "checkpoint_sha256": _sha256(args.chk),
            "formatted_checkpoint_sha256": _sha256(args.fchk),
            "gaussian_log_sha256": _sha256(args.log),
            "lcb26_geometry_sha256": _sha256(args.lcb_geometry),
            "fchk_role": "authoritative common-frame coordinates, masses and Hessian",
            "log_role": "normal termination and printed harmonic-frequency cross-check",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fchk", type=Path, required=True)
    parser.add_argument("--chk", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--gjf", type=Path, required=True)
    parser.add_argument("--lcb-geometry", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--parent-record", type=Path, required=True)
    args = parser.parse_args()
    payload = build_record(args)
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    parent = json.loads(args.parent_record.read_text(encoding="utf-8"))
    relative = str(args.record.relative_to(args.parent_record.parents[2]))
    records = [
        row for row in parent.get("vibro_rotational_records", ())
        if row.get("identifier") != payload["identifier"]
    ]
    records.append({
        "identifier": payload["identifier"],
        "path": relative,
        "schema": SCHEMA,
        "method": "MP2",
        "basis": "def2-TZVP",
        "hessian": "analytic",
        "target": "harmonic",
    })
    parent["vibro_rotational_records"] = records
    args.parent_record.write_text(json.dumps(parent, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "record": str(args.record),
        "alignment_rmsd_angstrom": payload["frame"]["mp2_to_ppcs2_rmsd_angstrom"],
        "frequency_crosscheck_cm-1": payload["harmonic_validation"]["recomputed_max_abs_error_cm-1"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
