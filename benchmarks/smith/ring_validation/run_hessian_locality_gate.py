#!/usr/bin/env python3
"""Compact GFN2-xTB Hessian-locality screen for ring-coordinate families."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_architect import build_sparse_gic_b_matrix_derivative  # noqa: E402
from matrix_chem import (  # noqa: E402
    BOHR_TO_ANGSTROM,
    preprocess_to_enriched_xyz,
    read_geometry,
    topology_snapshot_from_xyzin,
    write_validation_section,
)
from matrix_switch import STRICT_SWITCH  # noqa: E402
from matrix_smith import write_gicforge_build_sections  # noqa: E402
from matrix_xtb import hessian_input_from_xtb_files, read_xtb_point_result  # noqa: E402

from run_backtransformation_gate import _cp_evaluator, _smith_evaluator  # noqa: E402


HERE = Path(__file__).resolve().parent
REFERENCES = HERE / "results" / "references"
TARGETS = HERE / "results" / "backtransformation" / "targets"
SYSTEMS = (
    "cyclopentane",
    "tetrahydrofuran",
    "cyclohexane",
    "oxane",
    "cycloheptane",
    "cyclooctane",
    "cyclononane",
    "cyclodecane",
    "cyclododecane",
    "cyclohexadecane",
    "azulene",
    "decalin",
    "spiro_4_5_decane",
    "norbornane",
    "cubane",
)
MODELS = {
    "triangular_flap": "triangular_flap",
    "charm": "charm",
    "local_u_fourier": "local_out_of_plane",
    "legacy_dihedral_fourier": "endocyclic_dihedral",
}


def _run_xtb_hessian(source: Path, run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    executable = shutil.which("xtb")
    if executable is None:
        raise RuntimeError("xtb executable not found")
    run_dir.mkdir(parents=True, exist_ok=True)
    geometry = run_dir / "input.xyz"
    shutil.copyfile(source, geometry)
    completed = subprocess.run(
        [executable, "input.xyz", "--gfn", "2", "--hess", "--acc", "1.0"],
        cwd=run_dir,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=900.0,
        check=False,
    )
    output = run_dir / "xtb.out"
    output.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0 or not (run_dir / "hessian").exists():
        raise RuntimeError(f"GFN2-xTB Hessian failed for {source}")
    hessian_input = hessian_input_from_xtb_files(
        run_dir / "hessian",
        geometry=geometry,
        spectrum=run_dir / "vibspectrum",
        output=output,
        method="GFN2-xTB",
        version="6.7.1",
    )
    gradient_completed = subprocess.run(
        [executable, "input.xyz", "--gfn", "2", "--grad", "--acc", "1.0"],
        cwd=run_dir,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300.0,
        check=False,
    )
    gradient_output = run_dir / "xtb_grad.out"
    gradient_output.write_text(gradient_completed.stdout, encoding="utf-8")
    if gradient_completed.returncode != 0 or not (run_dir / "gradient").exists():
        raise RuntimeError(f"GFN2-xTB gradient failed for {source}")
    point = read_xtb_point_result(
        gradient_output,
        gradient=run_dir / "gradient",
        geometry=geometry,
    )
    bohr_per_angstrom = 1.0 / BOHR_TO_ANGSTROM
    return (
        np.asarray(hessian_input.cartesian_hessian, dtype=float) * bohr_per_angstrom**2,
        np.asarray(point.gradient_hartree_per_bohr, dtype=float) * bohr_per_angstrom,
    )


def _numerical_b_prime(evaluate, coordinates: np.ndarray) -> np.ndarray:
    step = 2.0e-5
    values, b_reference = evaluate(coordinates)
    output = np.zeros((len(values), coordinates.size, coordinates.size), dtype=float)
    for column in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += step
        minus[column] -= step
        _plus_values, plus_b = evaluate(plus.reshape(coordinates.shape))
        _minus_values, minus_b = evaluate(minus.reshape(coordinates.shape))
        output[:, :, column] = (plus_b - minus_b) / (2.0 * step)
    return 0.5 * (output + output.transpose(0, 2, 1))


def _metrics(
    family: str,
    definition,
    evaluate,
    coordinates: np.ndarray,
    hessian: np.ndarray,
    gradient: np.ndarray,
    *,
    cp_ring_count: int = 0,
) -> dict[str, object]:
    _values, b_matrix = evaluate(coordinates)
    if family == "cremer_pople_cartesian":
        b_prime = _numerical_b_prime(evaluate, coordinates)
        ring_count = cp_ring_count
        ring_indices = tuple(range(len(b_matrix) - ring_count, len(b_matrix)))
    else:
        b_prime = build_sparse_gic_b_matrix_derivative(
            definition,
            coordinates_angstrom=coordinates,
            zero_tolerance_per_angstrom2=1.0e-13,
        ).to_dense()
        ring_indices = tuple(
            index
            for index, coordinate in enumerate(definition.gics)
            if coordinate.family == "RING_PUCKER_COMPONENT"
        )
    skeleton_indices = tuple(index for index in range(len(b_matrix)) if index not in ring_indices)
    cartesian_from_q = np.linalg.pinv(b_matrix, rcond=1.0e-9)
    internal_gradient = np.linalg.pinv(b_matrix.T, rcond=1.0e-9) @ gradient
    curvature = np.einsum("i,iab->ab", internal_gradient, b_prime, optimize=True)
    internal_hessian = cartesian_from_q.T @ (hessian - curvature) @ cartesian_from_q
    coupling = internal_hessian[np.ix_(ring_indices, skeleton_indices)]
    ring_diagonal = np.abs(np.diag(internal_hessian)[list(ring_indices)])
    skeleton_diagonal = np.abs(np.diag(internal_hessian)[list(skeleton_indices)])
    scale = np.sqrt(np.outer(ring_diagonal, skeleton_diagonal))
    scale = np.maximum(scale, 1.0e-10)
    normalized = np.abs(coupling) / scale
    weights = np.sort((normalized.reshape(-1) ** 2))[::-1]
    if not len(weights) or float(np.sum(weights)) == 0.0:
        coupling_count_99 = 0
    else:
        coupling_count_99 = int(
            np.searchsorted(np.cumsum(weights), 0.99 * float(np.sum(weights))) + 1
        )
    per_row_support = []
    for row in b_matrix[list(ring_indices)]:
        per_atom = np.linalg.norm(row.reshape(-1, 3), axis=1)
        per_row_support.append(int(np.sum(per_atom > 1.0e-10)))
    normalized_rms = (
        float(np.linalg.norm(normalized, ord="fro") / np.sqrt(normalized.size))
        if normalized.size
        else 0.0
    )
    normalized_max = float(np.max(normalized)) if normalized.size else 0.0
    return {
        "coordinate_rank": int(np.linalg.matrix_rank(b_matrix, tol=1.0e-9)),
        "ring_row_count": len(ring_indices),
        "ring_mean_atom_support": float(np.mean(per_row_support)) if per_row_support else 0.0,
        "normalized_ring_skeleton_rms": normalized_rms,
        "normalized_ring_skeleton_max": normalized_max,
        "coupling_count_99_percent": coupling_count_99,
        "coupling_count_total": int(normalized.size),
        "coupling_fraction_99_percent": (
            float(coupling_count_99 / normalized.size) if normalized.size else 0.0
        ),
        "gradient_norm_hartree_per_angstrom": float(np.linalg.norm(gradient)),
        "curvature_correction_fraction": float(
            np.linalg.norm(curvature, ord="fro") / max(np.linalg.norm(hessian, ord="fro"), 1.0e-16)
        ),
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument(
        "--merge",
        action="store_true",
        help="replace selected systems in an existing samples.csv",
    )
    return parser.parse_args()


def main() -> int:
    arguments = _arguments()
    output = HERE / "results" / "hessian_locality"
    output.mkdir(parents=True, exist_ok=True)
    selected_systems = tuple(arguments.systems)
    samples_path = output / "samples.csv"
    records = []
    if arguments.merge and samples_path.exists():
        with samples_path.open(newline="", encoding="utf-8") as stream:
            records = [
                record
                for record in csv.DictReader(stream)
                if record["system"] not in selected_systems
            ]
    for system in selected_systems:
        for geometry_label, source in (
            ("reference", REFERENCES / f"{system}.xyz"),
            ("deformed", TARGETS / f"{system}.xyz"),
        ):
            hessian, gradient = _run_xtb_hessian(
                source,
                output / "xtb" / system / geometry_label,
            )
            geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
            coordinates = np.asarray(geometry.coordinates_angstrom, dtype=float)
            base = output / "contracts" / f"{system}_{geometry_label}.xyzin"
            base.parent.mkdir(parents=True, exist_ok=True)
            preprocess_to_enriched_xyz(source, base)
            write_validation_section(base)
            for family in ("cremer_pople_cartesian", *MODELS):
                contract = output / "contracts" / f"{system}_{geometry_label}_{family}.xyzin"
                shutil.copyfile(base, contract)
                if family == "cremer_pople_cartesian":
                    definition = write_gicforge_build_sections(
                        contract,
                        symmetrize=False,
                        ring_puckering_model="triangular_flap",
                    )
                    snapshot = topology_snapshot_from_xyzin(contract)
                    evaluate, selected = _cp_evaluator(
                        definition,
                        snapshot["rings"],
                        coordinates,
                        active_only=False,
                    )
                    cp_ring_count = len(selected)
                else:
                    definition = write_gicforge_build_sections(
                        contract,
                        symmetrize=False,
                        ring_puckering_model=MODELS[family],
                    )
                    evaluate = _smith_evaluator(definition)
                    cp_ring_count = 0
                record = {
                    "system": system,
                    "geometry": geometry_label,
                    "family": family,
                    **_metrics(
                        family,
                        definition,
                        evaluate,
                        coordinates,
                        hessian,
                        gradient,
                        cp_ring_count=cp_ring_count,
                    ),
                }
                records.append(record)
                print(
                    f"{system} {geometry_label} {family}: "
                    f"rms={record['normalized_ring_skeleton_rms']:.3e} "
                    f"n99={record['coupling_count_99_percent']}/{record['coupling_count_total']}",
                    flush=True,
                )
    records.sort(key=lambda record: (SYSTEMS.index(record["system"]), record["geometry"], record["family"]))
    with samples_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary_rows = []
    for family in ("cremer_pople_cartesian", *MODELS):
        selected = [record for record in records if record["family"] == family]
        summary_rows.append(
            {
                "family": family,
                "cases": len(selected),
                "normalized_coupling_rms_median": float(
                    np.median(
                        [float(record["normalized_ring_skeleton_rms"]) for record in selected]
                    )
                ),
                "coupling_fraction_99_median": float(
                    np.median(
                        [float(record["coupling_fraction_99_percent"]) for record in selected]
                    )
                ),
                "ring_mean_atom_support_median": float(
                    np.median([float(record["ring_mean_atom_support"]) for record in selected])
                ),
            }
        )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(summary_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)
    payload = {
        "schema": "matrix.smith.ring_hessian_locality_screen.v1",
        "screening_level": "GFN2-xTB analytic Hessian",
        "case_count": len(records),
        "hessian_count": len({(record["system"], record["geometry"]) for record in records}),
        "gradient_curvature_correction": True,
        "summary": summary_rows,
        "qm_final_required": False,
        "qm_final_reason": "set only after interpreting whether explicit force-field-transfer claims are retained",
    }
    (output / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
