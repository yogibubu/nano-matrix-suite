#!/usr/bin/env python3
"""Import the authorized B3LYP/6-31+G* comparison campaign.

The importer preserves the corpus atom order, aligns every optimized geometry
and analytic Hessian to the immutable LCB26 Cartesian frame, and records the
KeyMaker authorization and source hashes.  It does not modify the canonical
MP2 reference links in the LCB26 parent records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_chem import kabsch_align, kabsch_rotation, read_xyz
from matrix_chem.topology.elements import atomic_number
from matrix_core import resolve_keymaker_protocol
from matrix_gaussian import hessian_input_from_gaussian_log, summarize_gaussian_log
from matrix_link import align_cartesian_hessian_to_reference
from matrix_qm import cartesian_normal_modes_from_hessian


ANGSTROM_PER_BOHR = 0.529177210903
RECORD_SCHEMA = "matrix.lcb26.harmonic_record.v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _record(
    *,
    matrix_root: Path,
    run_root: Path,
    row: dict,
    protocol_id: str,
    protocol_sha256: str,
) -> dict:
    case_id = str(row["id"])
    geometry_path = matrix_root / str(row["geometry"])
    reference = read_xyz(geometry_path)
    case_root = run_root / case_id
    artifact_root = case_root / "remote-keymaker-artifacts"
    log_path = artifact_root / "qm-input" / "gauin.log"
    input_path = artifact_root / "qm-input" / "gauin.gjf"
    request_path = case_root / "request.json"
    authorization_path = case_root / "calculation-authorization-bundle.json"
    if not summarize_gaussian_log(log_path).normal_termination:
        raise ValueError(f"{case_id}: GDV log lacks normal termination")
    data = hessian_input_from_gaussian_log(log_path)
    expected_numbers = tuple(int(atomic_number(atom)) for atom in reference.atoms)
    if tuple(int(value) for value in data.atomic_numbers) != expected_numbers:
        raise ValueError(f"{case_id}: GDV changed the frozen atom order")

    moving = np.asarray(data.cartesian_coordinates_bohr) * ANGSTROM_PER_BOHR
    fixed = np.asarray(reference.coordinates_angstrom)
    rotation = kabsch_rotation(moving, fixed)
    aligned = kabsch_align(moving, fixed)
    rotated_hessian = align_cartesian_hessian_to_reference(
        data.cartesian_hessian, moving, fixed
    )
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - fixed) ** 2, axis=1))))
    modes = cartesian_normal_modes_from_hessian(
        rotated_hessian,
        data.masses_amu,
        aligned / ANGSTROM_PER_BOHR,
        source=f"{row['lcb26_identifier']} B3LYP/6-31+G*",
    )
    printed = np.asarray(data.harmonic_frequencies_cm, dtype=float)
    if printed.shape != modes.frequencies_cm.shape:
        raise ValueError(f"{case_id}: printed and Hessian-derived ranks differ")
    spectral_error = float(np.max(np.abs(modes.frequencies_cm - printed)))
    if spectral_error > 2.0e-2:
        raise ValueError(
            f"{case_id}: Hessian/frequency mismatch {spectral_error:.3e} cm-1"
        )
    request = _json(request_path)
    result = _json(case_root / "result.json")
    if result.get("status") != "complete":
        raise ValueError(f"{case_id}: KeyMaker result is not complete")

    return {
        "schema": RECORD_SCHEMA,
        "identifier": (
            f"{row['lcb26_identifier']}:B3LYP-6-31+Gstar-harmonic"
        ),
        "parent_identifier": str(row["lcb26_identifier"]),
        "purpose": "independent LINK-XTB harmonic-Hessian scaling comparison",
        "target_quantity": (
            "B3LYP/6-31+G* harmonic force field; not experimental fundamentals"
        ),
        "electronic_structure": {
            "method": "B3LYP",
            "basis": "6-31+G*",
            "environment": "gas phase",
            "optimization": "analytic gradient",
            "hessian": "analytic Cartesian",
            "charge": 0,
            "multiplicity": 1,
        },
        "atoms": list(reference.atoms),
        "atom_map": {
            "lcb26_to_b3lyp_one_based": list(range(1, len(reference.atoms) + 1)),
            "status": "CERTIFIED_IDENTITY",
            "evidence": "authorized KeyMaker calculation preserved the frozen corpus atom order",
        },
        "frame": {
            "stored_frame": "LCB26 parent Cartesian axes",
            "source_frame": "GDV final Cartesian axes",
            "row_vector_rotation_source_to_stored": rotation.tolist(),
            "source_centroid_angstrom": np.mean(moving, axis=0).tolist(),
            "stored_reference_centroid_angstrom": np.mean(fixed, axis=0).tolist(),
            "proper_rotation_determinant": float(np.linalg.det(rotation)),
            "b3lyp_to_parent_rmsd_angstrom": rmsd,
        },
        "optimized_coordinates_angstrom_in_lcb26_frame": aligned.tolist(),
        "masses_amu": np.asarray(data.masses_amu).tolist(),
        "cartesian_hessian": {
            "units": "hartree/bohr^2",
            "dimension": int(rotated_hessian.shape[0]),
            "values": rotated_hessian.tolist(),
        },
        "harmonic_frequencies_cm-1": printed.tolist(),
        "harmonic_validation": {
            "recomputed_max_abs_error_cm-1": spectral_error,
            "recomputed_tolerance_cm-1": 2.0e-2,
            "hessian_serialization": "Gaussian-family printed Cartesian force constants",
            "external_rank": int(modes.external_rank),
            "negative_modes_below_minus_10_cm-1": int(np.sum(printed < -10.0)),
            "lowest_mode_cm-1": float(printed[0]),
            "low_mode_policy": (
                "retain in record; exclude explicitly from ordinary-mode fitting"
            ),
        },
        "provenance": {
            "entrypoint": "KEYMAKER",
            "keymaker_protocol_id": protocol_id,
            "keymaker_protocol_sha256": protocol_sha256,
            "authorization_bundle_sha256": _sha256(authorization_path),
            "request_sha256": _sha256(request_path),
            "optimization_input_sha256": _sha256(input_path),
            "hessian_source_sha256": _sha256(log_path),
            "lcb26_geometry_sha256": _sha256(geometry_path),
            "route": str(request["options"]["route"]),
            "execution_target": "MAC-STUDIO",
            "threads": 2,
            "memory_gb": 8,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    matrix_root = args.matrix_root.expanduser().resolve()
    campaign_path = args.campaign.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    records_root = output_root / "records"
    records_root.mkdir(parents=True, exist_ok=True)
    protocol = resolve_keymaker_protocol("lcb26-b3lyp-harmonic.v1")
    campaign = _json(campaign_path)
    imported = []
    for row in campaign["cases"]:
        payload = _record(
            matrix_root=matrix_root,
            run_root=run_root,
            row=row,
            protocol_id=protocol.protocol_id,
            protocol_sha256=protocol.sha256,
        )
        target = records_root / f"{row['id']}.json"
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        row["harmonic_record"] = str(target.relative_to(matrix_root))
        row["status"] = "COMPLETE"
        imported.append({
            "id": row["id"],
            "lowest_frequency_cm-1": payload["harmonic_validation"]["lowest_mode_cm-1"],
            "negative_modes_below_minus_10_cm-1": payload["harmonic_validation"]["negative_modes_below_minus_10_cm-1"],
        })
    campaign.update({
        "title": "B3LYP/6-31+G* comparison for transferable LINK-XTB Hessian correction",
        "reference_level": "B3LYP/6-31+G*",
        "reference_target": "analytic harmonic Hessians at B3LYP/6-31+G* minima",
        "keymaker_protocol": {
            "id": protocol.protocol_id,
            "sha256": protocol.sha256,
        },
    })
    output_campaign = output_root / "campaign.v1.json"
    output_campaign.write_text(json.dumps(campaign, indent=2) + "\n", encoding="utf-8")
    (output_root / "import-summary.json").write_text(
        json.dumps({"status": "COMPLETE", "cases": imported}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output_campaign)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
