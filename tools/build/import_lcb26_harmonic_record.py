#!/usr/bin/env python3
"""Import one authorized MP2/def2-TZVP harmonic calculation into LCB26."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_chem import (
    MolecularGeometry,
    kabsch_align,
    kabsch_rotation,
    read_geometry,
    read_xyzin_geometry,
    read_xyz,
)
from matrix_chem.topology.elements import atomic_number
from matrix_link import align_cartesian_hessian_to_reference
from matrix_qm import cartesian_normal_modes_from_hessian, hessian_input_from_engine
from matrix_core import resolve_keymaker_protocol


SCHEMA = "matrix.lcb26.harmonic_record.v1"
ANGSTROM_PER_BOHR = 0.529177210903


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _parent_row(root: Path, identifier: str) -> dict:
    index = _load_json(root / "enriched" / "index.json")
    rows = [row for row in index.get("records", ()) if row.get("identifier") == identifier]
    if len(rows) != 1:
        raise ValueError(f"expected one LCB26 parent {identifier!r}, found {len(rows)}")
    return rows[0]


def _certify_authorization(plan_path: Path, bundle_path: Path) -> tuple[dict, dict]:
    plan = _load_json(plan_path)
    bundle = _load_json(bundle_path)
    plan_sha = str(plan.get("plan_sha256", ""))
    approved = str(bundle.get("authorization", {}).get("plan_sha256", ""))
    if not plan_sha or approved != plan_sha:
        raise ValueError("KEYMAKER authorization does not match the frozen launch plan")
    if bundle.get("plan") != plan:
        raise ValueError("KEYMAKER authorization bundle contains a different launch plan")
    return plan, bundle


def build_record(args: argparse.Namespace) -> tuple[dict, Path, dict]:
    root = args.lcb_root.expanduser().resolve()
    row = _parent_row(root, args.parent_identifier)
    parent_path = root / str(row["record_path"])
    parent = _load_json(parent_path)
    reference = read_xyz(root / str(row["geometry_path"]))

    if args.optimization_input.suffix.casefold() == ".xyzin":
        parsed = read_xyzin_geometry(args.optimization_input)
        optimization_input = MolecularGeometry(
            atoms=parsed.atoms,
            coordinates_angstrom=parsed.coordinates_angstrom,
        )
    else:
        optimization_input = read_geometry(args.optimization_input)
    if optimization_input.atoms != reference.atoms:
        raise ValueError("KEYMAKER optimization input changes the LCB26 atom order")
    start_coordinates = np.asarray(optimization_input.coordinates_angstrom)
    reference_coordinates = np.asarray(reference.coordinates_angstrom)
    start_rotation = kabsch_rotation(start_coordinates, reference_coordinates)
    start_aligned = kabsch_align(start_coordinates, reference_coordinates)
    start_error = float(np.max(np.abs(start_aligned - reference_coordinates)))
    if start_error > 1.0e-7:
        raise ValueError(
            f"KEYMAKER optimization did not start from a rigid transform of the exact "
            f"LCB26 geometry (aligned max error {start_error:.3e} A)"
        )

    plan, _bundle = _certify_authorization(args.launch_plan, args.authorization_bundle)
    protocol = resolve_keymaker_protocol(args.keymaker_protocol_id)
    if protocol.status != "approved" or protocol.sha256 != args.keymaker_protocol_sha256:
        raise ValueError("LCB26 harmonic record does not match the approved KeyMaker protocol")
    if (
        args.engine.strip().casefold() in {"gdv", "gaussian", "g16"}
        and args.hessian_source.suffix.casefold() not in {".fchk", ".fch"}
    ):
        from matrix_gaussian import summarize_gaussian_log

        if not summarize_gaussian_log(args.hessian_source).normal_termination:
            raise ValueError("Gaussian-family harmonic source lacks normal termination")
    hessian = hessian_input_from_engine(args.engine, args.hessian_source)
    expected_numbers = tuple(int(atomic_number(atom)) for atom in reference.atoms)
    if tuple(int(value) for value in hessian.atomic_numbers) != expected_numbers:
        raise ValueError("harmonic calculation changes the LCB26 atom order")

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
        source=f"LCB26 {args.parent_identifier} MP2/def2-TZVP",
    )
    printed = np.asarray(hessian.harmonic_frequencies_cm, dtype=float)
    if printed.shape != modes.frequencies_cm.shape:
        raise ValueError("printed and Hessian-derived vibrational spectra have different ranks")
    spectral_error = float(np.max(np.abs(modes.frequencies_cm - printed)))
    source_is_formatted_checkpoint = args.hessian_source.suffix.casefold() in {".fchk", ".fch"}
    spectral_tolerance = 5.0e-3 if source_is_formatted_checkpoint else 2.0e-2
    if spectral_error > spectral_tolerance:
        raise ValueError(f"Hessian/frequency mismatch {spectral_error:.3e} cm-1")

    short_id = args.parent_identifier.rsplit(":", 1)[-1]
    record_identifier = f"{args.parent_identifier}:MP2-def2-TZVP-harmonic"
    payload = {
        "schema": SCHEMA,
        "identifier": record_identifier,
        "parent_identifier": args.parent_identifier,
        "purpose": "transferable LINK-XTB geometry and harmonic-Hessian correction",
        "target_quantity": "MP2/def2-TZVP harmonic force field; not experimental fundamentals",
        "electronic_structure": {
            "method": "MP2",
            "basis": "def2-TZVP",
            "environment": "gas phase",
            "optimization": "analytic gradient",
            "hessian": "analytic Cartesian",
            "charge": int(row.get("charge", 0)),
            "multiplicity": int(row.get("multiplicity", 1)),
        },
        "atoms": list(reference.atoms),
        "atom_map": {
            "lcb26_to_mp2_one_based": list(range(1, len(reference.atoms) + 1)),
            "status": "CERTIFIED_IDENTITY",
            "evidence": "authorized KEYMAKER optimization started from the exact ordered LCB26 geometry",
            "starting_geometry_aligned_max_abs_error_angstrom": start_error,
            "starting_geometry_rotation_to_lcb26": start_rotation.tolist(),
        },
        "frame": {
            "stored_frame": "LCB26 parent Cartesian axes",
            "source_frame": f"{args.engine} final Cartesian axes",
            "row_vector_rotation_source_to_stored": rotation.tolist(),
            "source_centroid_angstrom": np.mean(moving, axis=0).tolist(),
            "stored_reference_centroid_angstrom": np.mean(fixed, axis=0).tolist(),
            "proper_rotation_determinant": float(np.linalg.det(rotation)),
            "mp2_to_parent_rmsd_angstrom": rmsd,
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
            "recomputed_tolerance_cm-1": spectral_tolerance,
            "hessian_serialization": (
                "formatted-checkpoint full precision"
                if source_is_formatted_checkpoint
                else "Gaussian-family printed Cartesian force constants"
            ),
            "external_rank": int(modes.external_rank),
            "negative_modes_below_minus_10_cm-1": int(np.sum(printed < -10.0)),
            "lowest_mode_cm-1": float(printed[0]),
            "low_mode_policy": "retain in record; exclude explicitly from ordinary-mode XTB fitting",
        },
        "rotational_spectroscopy": {
            "status": "PENDING_CURATED_DELTAVIB_AND_EXPERIMENTAL_CONSTANTS",
            "policy": "attach only source-cited DeltaVib and experimental equilibrium/ground-state constants",
        },
        "provenance": {
            "entrypoint": "KEYMAKER",
            "keymaker_protocol_id": protocol.protocol_id,
            "keymaker_protocol_sha256": protocol.sha256,
            "launch_plan_sha256": str(plan["plan_sha256"]),
            "optimization_input_sha256": _sha256(args.optimization_input),
            "hessian_input_sha256": _sha256(args.hessian_input),
            "hessian_source_sha256": _sha256(args.hessian_source),
            "lcb26_geometry_sha256": _sha256(root / str(row["geometry_path"])),
            "authorization_bundle_sha256": _sha256(args.authorization_bundle),
        },
    }
    record = args.record or root / "harmonic" / "MP2_def2-TZVP" / f"{short_id}.json"
    return payload, record.resolve(), parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lcb-root", type=Path, required=True)
    parser.add_argument("--parent-identifier", required=True)
    parser.add_argument("--optimization-input", type=Path, required=True)
    parser.add_argument("--hessian-input", type=Path, required=True)
    parser.add_argument("--hessian-source", type=Path, required=True)
    parser.add_argument("--engine", default="gdv")
    parser.add_argument("--launch-plan", type=Path, required=True)
    parser.add_argument("--authorization-bundle", type=Path, required=True)
    parser.add_argument("--keymaker-protocol-id", required=True)
    parser.add_argument("--keymaker-protocol-sha256", required=True)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()

    payload, record, parent = build_record(args)
    root = args.lcb_root.expanduser().resolve()
    row = _parent_row(root, args.parent_identifier)
    parent_path = root / str(row["record_path"])
    if root not in record.parents:
        raise ValueError("harmonic record must remain inside the LCB26 library")
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    links = [
        item for item in parent.get("vibro_rotational_records", ())
        if item.get("identifier") != payload["identifier"]
    ]
    links.append({
        "identifier": payload["identifier"],
        "path": str(record.relative_to(root)),
        "schema": SCHEMA,
        "method": "MP2",
        "basis": "def2-TZVP",
        "hessian": "analytic",
        "target": "harmonic",
    })
    parent["vibro_rotational_records"] = links
    parent_path.write_text(json.dumps(parent, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "record": str(record),
        "alignment_rmsd_angstrom": payload["frame"]["mp2_to_parent_rmsd_angstrom"],
        "frequency_crosscheck_cm-1": payload["harmonic_validation"]["recomputed_max_abs_error_cm-1"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
