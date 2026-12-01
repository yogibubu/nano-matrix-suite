#!/usr/bin/env python3
"""Compare ring charts on identical Cartesian target displacements."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import (  # noqa: E402
    preprocess_to_enriched_xyz,
    read_geometry,
    topology_snapshot_from_xyzin,
    write_validation_section,
    write_xyz,
)
from matrix_switch import STRICT_SWITCH  # noqa: E402
from matrix_link.internal_coordinates import nonlinear_internal_coordinate_step  # noqa: E402
from matrix_smith import (  # noqa: E402
    FrozenGIC,
    build_gic_b_matrix,
    evaluate_gic_subset,
    evaluate_gic_values,
    write_gicforge_build_sections,
)


HERE = Path(__file__).resolve().parent
REFERENCES = HERE / "results" / "references"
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


def _internal_displacement(coordinates: np.ndarray, rms: float = 0.04) -> np.ndarray:
    size = len(coordinates)
    index = np.arange(size, dtype=float) + 1.0
    raw = np.column_stack(
        (
            np.sin(0.73 * index + 0.11),
            np.cos(1.17 * index - 0.23),
            np.sin(1.91 * index + 0.37),
        )
    )
    raw -= np.mean(raw, axis=0)
    centered = coordinates - np.mean(coordinates, axis=0)
    rotation_map = np.zeros((3 * size, 3), dtype=float)
    for atom, (x, y, z) in enumerate(centered):
        rotation_map[3 * atom : 3 * atom + 3] = np.asarray(
            ((0.0, z, -y), (-z, 0.0, x), (y, -x, 0.0))
        )
    vector = raw.reshape(-1)
    vector -= rotation_map @ (np.linalg.pinv(rotation_map) @ vector)
    displacement = vector.reshape(size, 3)
    displacement -= np.mean(displacement, axis=0)
    displacement *= float(rms) / float(np.sqrt(np.mean(displacement * displacement)))
    return displacement


def _cp_normal(coordinates: np.ndarray) -> np.ndarray:
    centered = coordinates - np.mean(coordinates, axis=0)
    phase = 2.0 * np.pi * np.arange(len(coordinates), dtype=float) / float(len(coordinates))
    sine = np.sum(centered * np.sin(phase)[:, None], axis=0)
    cosine = np.sum(centered * np.cos(phase)[:, None], axis=0)
    normal = np.cross(sine, cosine)
    return normal / np.linalg.norm(normal)


def _cp_components(coordinates: np.ndarray, reference_normal: np.ndarray) -> np.ndarray:
    normal = _cp_normal(coordinates)
    if float(np.dot(normal, reference_normal)) < 0.0:
        normal = -normal
    heights = (coordinates - np.mean(coordinates, axis=0)) @ normal
    size = len(coordinates)
    atom = np.arange(size, dtype=float)
    output = []
    for harmonic in range(2, (size - 1) // 2 + 1):
        phase = 2.0 * np.pi * harmonic * atom / float(size)
        scale = np.sqrt(2.0 / float(size))
        output.extend(
            (scale * float(heights @ np.cos(phase)), scale * float(heights @ np.sin(phase)))
        )
    if size % 2 == 0:
        output.append(float(heights @ ((-1.0) ** atom)) / np.sqrt(float(size)))
    return np.asarray(output)


def _finite_b(function: Callable[[np.ndarray], np.ndarray], coordinates: np.ndarray) -> np.ndarray:
    step = 2.0e-6
    reference = function(coordinates)
    output = np.zeros((len(reference), coordinates.size), dtype=float)
    for column in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += step
        minus[column] -= step
        output[:, column] = (
            function(plus.reshape(coordinates.shape))
            - function(minus.reshape(coordinates.shape))
        ) / (2.0 * step)
    return output


def _smith_evaluator(definition):
    def evaluate(coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = evaluate_gic_values(definition, coordinates_angstrom=coordinates)
        b_matrix = np.asarray(
            build_gic_b_matrix(definition, coordinates_angstrom=coordinates).rows,
            dtype=float,
        )
        return values, b_matrix

    return evaluate


def _active_ring_evaluator(definition):
    """Expose only ring-coordinate rows to the nonlinear back-transform."""
    active = tuple(
        index
        for index, coordinate in enumerate(definition.gics)
        if coordinate.family == "RING_PUCKER_COMPONENT"
    )
    if not active:
        return None, ()
    def evaluate(coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return evaluate_gic_subset(
            definition,
            active,
            coordinates_angstrom=coordinates,
        )

    return evaluate, active


def _cp_evaluator(base_definition, rings, reference: np.ndarray, *, active_only: bool = True):
    ring_indices = tuple(
        index
        for index, coordinate in enumerate(base_definition.gics)
        if coordinate.family == "RING_PUCKER_COMPONENT"
    )
    expected_cp_rank = len(ring_indices)
    if expected_cp_rank == 0 and active_only:
        return None, ()
    ring_atoms = tuple(tuple(int(atom) - 1 for atom in ring["atoms"]) for ring in rings)
    normals = tuple(_cp_normal(reference[list(atoms)]) for atoms in ring_atoms)

    def raw_cp(coordinates: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                _cp_components(coordinates[list(atoms)], normal)
                for atoms, normal in zip(ring_atoms, normals, strict=True)
            ]
        )

    cp_b = _finite_b(raw_cp, reference)
    selected_cp = []
    current = np.zeros((0, reference.size), dtype=float)
    current_rank = 0
    if expected_cp_rank:
        for index, row in enumerate(cp_b):
            trial = np.vstack((current, row))
            trial_rank = int(np.linalg.matrix_rank(trial, tol=1.0e-9))
            if trial_rank > current_rank:
                selected_cp.append(index)
                current = trial
                current_rank = trial_rank
            if current_rank == expected_cp_rank:
                break
    if current_rank < expected_cp_rank:
        raise RuntimeError(
            f"Cremer-Pople ring rows reach rank {current_rank}, expected {expected_cp_rank}"
        )

    if active_only:
        def evaluate(coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cp_values = raw_cp(coordinates)[selected_cp]
            current_cp_b = _finite_b(raw_cp, coordinates)[selected_cp]
            return cp_values, current_cp_b

        return evaluate, tuple(selected_cp)

    candidate_gics = tuple(
        FrozenGIC(
            identifier=f"CPBASE{index:04d}",
            name=f"CPBASE{index:04d}",
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression="SMITH_ACTIVE",
            coefficients=((primitive.identifier, 1.0),),
        )
        for index, primitive in enumerate(base_definition.primitives, start=1)
        if primitive.family != "RING_PUCKER_COMPONENT"
    )
    candidate_definition = replace(base_definition, gics=candidate_gics)
    candidate_evaluate = _smith_evaluator(candidate_definition)
    _candidate_values, candidate_b = candidate_evaluate(reference)
    selected_nonring = []
    target_rank = int(base_definition.target_rank)
    for index, row in enumerate(candidate_b):
        trial = np.vstack((current, row))
        trial_rank = int(np.linalg.matrix_rank(trial, tol=1.0e-9))
        if trial_rank > current_rank:
            selected_nonring.append(index)
            current = trial
            current_rank = trial_rank
        if current_rank == target_rank:
            break
    if current_rank != target_rank:
        raise RuntimeError(
            f"Cremer-Pople plus non-ring primitive rows reach rank {current_rank}, "
            f"expected {target_rank}"
        )

    def evaluate(coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        candidate_values, current_candidate_b = candidate_evaluate(coordinates)
        cp_values = raw_cp(coordinates)[selected_cp]
        current_cp_b = _finite_b(raw_cp, coordinates)[selected_cp]
        return (
            np.concatenate((candidate_values[selected_nonring], cp_values)),
            np.vstack((current_candidate_b[selected_nonring], current_cp_b)),
        )

    return evaluate, tuple(selected_cp)


def _run_model(
    system: str,
    family: str,
    reference: np.ndarray,
    target: np.ndarray,
    contract: Path,
) -> tuple[dict[str, object], np.ndarray]:
    if family == "cremer_pople_cartesian":
        definition = write_gicforge_build_sections(
            contract,
            symmetrize=False,
            ring_puckering_model="triangular_flap",
        )
        snapshot = topology_snapshot_from_xyzin(contract)
        evaluate, active_rows = _cp_evaluator(definition, snapshot["rings"], reference)
    else:
        definition = write_gicforge_build_sections(
            contract,
            symmetrize=False,
            ring_puckering_model=MODELS[family],
        )
        evaluate, active_rows = _active_ring_evaluator(definition)
    if evaluate is None:
        return (
            {
                "system": system,
                "family": family,
                "active_b_rows": 0,
                "active_atoms": 0,
                "cp_selected_rows": "",
                "converged": True,
                "iterations": 0,
                "coordinate_residual_norm": 0.0,
                "realized_cartesian_rms_angstrom": 0.0,
                "target_direction_overlap": 0.0,
                "passed": True,
                "note": "no independent ring-puckering row after global rank reduction",
            },
            reference.copy(),
        )
    reference_values, reference_b = evaluate(reference)
    target_values, _target_b = evaluate(target)
    result = nonlinear_internal_coordinate_step(
        reference,
        target_values,
        evaluate,
        max_iterations=100,
        tolerance=1.0e-9,
        max_cartesian_step_angstrom=0.20,
    )
    realized_step = result.coordinates_angstrom - reference
    target_step = target - reference
    cartesian_rms = float(np.sqrt(np.mean(realized_step * realized_step)))
    denominator = float(np.linalg.norm(realized_step) * np.linalg.norm(target_step))
    overlap = (
        float(np.sum(realized_step * target_step)) / denominator if denominator > 0.0 else 0.0
    )
    residual_norm = float(np.linalg.norm(result.residual))
    active_atoms = int(
        np.count_nonzero(
            np.any(
                np.abs(reference_b).reshape(len(reference_b), -1, 3) > 1.0e-10,
                axis=(0, 2),
            )
        )
    )
    passed = bool(result.converged and residual_norm <= 1.0e-8)
    return (
        {
            "system": system,
            "family": family,
            "active_b_rows": len(target_values),
            "active_atoms": active_atoms,
            "cp_selected_rows": (
                ",".join(str(index) for index in active_rows)
                if family == "cremer_pople_cartesian"
                else ""
            ),
            "converged": bool(result.converged),
            "iterations": int(result.iterations),
            "coordinate_residual_norm": residual_norm,
            "realized_cartesian_rms_angstrom": cartesian_rms,
            "target_direction_overlap": overlap,
            "passed": passed,
            "note": "",
        },
        result.coordinates_angstrom,
    )


def main() -> int:
    output = HERE / "results" / "backtransformation"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    families = ("cremer_pople_cartesian", *MODELS)
    for system in SYSTEMS:
        source = REFERENCES / f"{system}.xyz"
        geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
        reference = np.asarray(geometry.coordinates_angstrom, dtype=float)
        displacement = _internal_displacement(reference)
        target = reference + displacement
        write_xyz(
            output / "targets" / f"{system}.xyz",
            geometry.atoms,
            target,
            comment=f"{system}; deterministic internal displacement RMS=0.04 Angstrom",
        )
        base_contract = output / "contracts" / f"{system}.xyzin"
        base_contract.parent.mkdir(parents=True, exist_ok=True)
        preprocess_to_enriched_xyz(source, base_contract)
        write_validation_section(base_contract)
        for family in families:
            contract = output / "contracts" / f"{system}_{family}.xyzin"
            shutil.copyfile(base_contract, contract)
            record, realized = _run_model(system, family, reference, target, contract)
            records.append(record)
            write_xyz(
                output / "realized" / f"{system}_{family}.xyz",
                geometry.atoms,
                realized,
                comment=(
                    f"{system} {family}; converged={record['converged']}; "
                    f"iterations={record['iterations']}"
                ),
            )
            print(
                f"{system} {family}: {'PASS' if record['passed'] else 'FAIL'} "
                f"iter={record['iterations']} qres={record['coordinate_residual_norm']:.3e} "
                f"step={record['realized_cartesian_rms_angstrom']:.3e}",
                flush=True,
            )
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    failed = [record for record in records if not record["passed"]]
    summary = {
        "schema": "matrix.smith.ring_backtransformation_validation.v1",
        "cartesian_target_policy": (
            "same deterministic rigid-projected RMS=0.04 Angstrom displacement per system; "
            "the subset evaluator constructs only the involved ring-coordinate rows of B "
            "and their contributing primitives for each nonlinear solve"
        ),
        "case_count": len(records),
        "passed_count": len(records) - len(failed),
        "failed": failed,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
