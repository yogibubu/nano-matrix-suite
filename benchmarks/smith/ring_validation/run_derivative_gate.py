#!/usr/bin/env python3
"""Run the frozen analytic-derivative and rigid-motion validation gate."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_architect import (  # noqa: E402
    build_sparse_gic_b_matrix_derivative,
    build_sparse_gic_b_matrix_derivative_numerical,
)
from matrix_smith import (  # noqa: E402
    FrozenGIC,
    GICDefinition,
    GICPrimitive,
    build_gic_b_matrix,
    evaluate_gic_values,
)
from matrix_smith.runtime.gicforge_python import (  # noqa: E402
    _cyclic_coordinates,
    _cyclic_charm_coordinates,
    _cyclic_out_of_plane_coordinates,
    _cyclic_triangular_flap_coordinates,
)


HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
SETTINGS = PROTOCOL["derivatives"]


def _geometry(ring_size: int) -> np.ndarray:
    index = np.arange(ring_size, dtype=float)
    phase = 2.0 * np.pi * index / float(ring_size)
    radius = 1.28 * (1.0 + 0.031 * np.cos(phase - 0.41))
    z = 0.17 * np.cos(2.0 * phase + 0.23) + 0.047 * np.sin(
        min(3, ring_size // 2) * phase - 0.19
    )
    return np.column_stack((radius * np.cos(phase), 0.94 * radius * np.sin(phase), z))


def _chart(family: str, ring: tuple[int, ...], coordinates: np.ndarray):
    common = dict(coords=coordinates, prefix="RPck", start=1)
    if family == "triangular_flap":
        return _cyclic_triangular_flap_coordinates(ring, **common)
    if family == "charm":
        return _cyclic_charm_coordinates(ring, **common)
    if family == "local_u_fourier":
        return _cyclic_out_of_plane_coordinates(ring, **common)
    if family == "legacy_dihedral_fourier":
        return _cyclic_coordinates(ring, valence_angle=False, **common)
    raise ValueError(family)


def _definition(family: str, coordinates: np.ndarray) -> GICDefinition:
    chart = _chart(family, tuple(range(len(coordinates))), coordinates)
    unique = tuple(
        dict.fromkeys(primitive for coordinate in chart for _, primitive in coordinate.terms)
    )
    identifiers = {
        primitive: f"P{index:04d}" for index, primitive in enumerate(unique, start=1)
    }
    functions = {
        "dihedral": "D",
        "out_of_plane": "U",
        "out_of_plane_height": "H",
    }
    primitives = tuple(
        GICPrimitive(
            identifier=identifiers[primitive],
            name=identifiers[primitive],
            family="RING_PUCKER_SOURCE",
            function=functions[primitive.kind],
            atoms=tuple(atom + 1 for atom in primitive.atoms),
        )
        for primitive in unique
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"GIC{index:04d}",
            name=coordinate.name,
            family="RING_PUCKER_COMPONENT",
            irrep="A",
            primitive_id=identifiers[coordinate.terms[0][1]],
            gaussian_expression="NONE",
            coefficients=tuple(
                (identifiers[primitive], float(coefficient))
                for coefficient, primitive in coordinate.terms
            ),
        )
        for index, coordinate in enumerate(chart, start=1)
    )
    return GICDefinition(
        backend="ring-validation",
        point_group="C1",
        symmetrize=False,
        target_rank=len(coordinates) - 3,
        rank=len(coordinates) - 3,
        candidate_count=len(primitives),
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )


def _finite_b(definition: GICDefinition, coordinates: np.ndarray, step: float) -> np.ndarray:
    rows = len(definition.gics)
    output = np.zeros((rows, coordinates.size), dtype=float)
    for column in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += step
        minus[column] -= step
        output[:, column] = (
            evaluate_gic_values(definition, coordinates_angstrom=plus.reshape(coordinates.shape))
            - evaluate_gic_values(definition, coordinates_angstrom=minus.reshape(coordinates.shape))
        ) / (2.0 * step)
    return output


def _rotation() -> np.ndarray:
    axis = np.asarray((0.31, -0.52, 0.79), dtype=float)
    axis /= np.linalg.norm(axis)
    angle = 0.73
    cross = np.asarray(
        ((0.0, -axis[2], axis[1]), (axis[2], 0.0, -axis[0]), (-axis[1], axis[0], 0.0))
    )
    return np.eye(3) * np.cos(angle) + (1.0 - np.cos(angle)) * np.outer(axis, axis) + np.sin(angle) * cross


def _rotate_b(matrix: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    return (matrix.reshape(matrix.shape[0], -1, 3) @ rotation.T).reshape(matrix.shape)


def _rotate_b_prime(tensor: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    rows, cartesian, _ = tensor.shape
    natoms = cartesian // 3
    blocks = tensor.reshape(rows, natoms, 3, natoms, 3)
    return np.einsum("ai,rminj,bj->rmanb", rotation, blocks, rotation, optimize=True).reshape(
        tensor.shape
    )


def _run_case(ring_size: int, family: str) -> dict[str, object]:
    coordinates = _geometry(ring_size)
    definition = _definition(family, coordinates)
    values = evaluate_gic_values(definition, coordinates_angstrom=coordinates)
    analytic_b = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=coordinates).rows,
        dtype=float,
    )
    numerical_b = _finite_b(
        definition,
        coordinates,
        float(SETTINGS["b_finite_difference_step_angstrom"]),
    )
    analytic_b_prime_contract = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-14,
    )
    analytic_b_prime = analytic_b_prime_contract.to_dense()
    numerical_b_prime = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=float(SETTINGS["b_prime_finite_difference_step_angstrom"]),
        zero_tolerance_per_angstrom2=1.0e-14,
    ).to_dense()

    translated = coordinates + np.asarray((1.73, -0.81, 0.44))
    translated_values = evaluate_gic_values(definition, coordinates_angstrom=translated)
    rotation = _rotation()
    rotated = coordinates @ rotation.T + np.asarray((-0.37, 0.58, 1.12))
    rotated_values = evaluate_gic_values(definition, coordinates_angstrom=rotated)
    rotated_b = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=rotated).rows,
        dtype=float,
    )
    rotated_b_prime = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=rotated,
        zero_tolerance_per_angstrom2=1.0e-14,
    ).to_dense()

    errors = {
        "b_max_abs_error": float(np.max(np.abs(analytic_b - numerical_b))),
        "b_prime_max_abs_error": float(np.max(np.abs(analytic_b_prime - numerical_b_prime))),
        "translation_value_error": float(np.max(np.abs(values - translated_values))),
        "rotation_value_error": float(np.max(np.abs(values - rotated_values))),
        "rotation_b_covariance_error": float(
            np.max(np.abs(rotated_b - _rotate_b(analytic_b, rotation)))
        ),
        "rotation_b_prime_covariance_error": float(
            np.max(np.abs(rotated_b_prime - _rotate_b_prime(analytic_b_prime, rotation)))
        ),
    }
    acceptance = SETTINGS["acceptance"]
    passed = (
        int(np.linalg.matrix_rank(analytic_b, tol=1.0e-9)) == ring_size - 3
        and analytic_b_prime_contract.numerical_fallback_primitives == ()
        and all(errors[key] <= float(acceptance[key]) for key in errors)
    )
    return {
        "ring_size": ring_size,
        "family": family,
        "rows": len(definition.gics),
        "rank": int(np.linalg.matrix_rank(analytic_b, tol=1.0e-9)),
        "analytic_primitive_count": analytic_b_prime_contract.analytic_primitive_count,
        "numerical_fallback_count": len(
            analytic_b_prime_contract.numerical_fallback_primitives
        ),
        **errors,
        "passed": passed,
    }


def main() -> int:
    output = HERE / "results" / "derivatives"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for ring_size in SETTINGS["ring_sizes"]:
        for family in SETTINGS["families"]:
            record = _run_case(int(ring_size), str(family))
            records.append(record)
            print(
                f"N={ring_size} family={family} rank={record['rank']}/{int(ring_size) - 3} "
                f"status={'PASS' if record['passed'] else 'FINDING'}",
                flush=True,
            )
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]))
        writer.writeheader()
        writer.writerows(records)
    mandatory_families = set(SETTINGS["mandatory_families"])
    mandatory_failed = [
        record
        for record in records
        if record["family"] in mandatory_families and not record["passed"]
    ]
    control_findings = [
        record
        for record in records
        if record["family"] not in mandatory_families and not record["passed"]
    ]
    payload = {
        "schema": "matrix.smith.ring_derivative_validation.v1",
        "protocol": "../../protocol.json",
        "case_count": len(records),
        "passed_count": sum(bool(record["passed"]) for record in records),
        "mandatory_passed": not mandatory_failed,
        "mandatory_failed": mandatory_failed,
        "control_findings": control_findings,
        "maxima": {
            key: max(float(record[key]) for record in records)
            for key in (
                "b_max_abs_error",
                "b_prime_max_abs_error",
                "translation_value_error",
                "rotation_value_error",
                "rotation_b_covariance_error",
                "rotation_b_prime_covariance_error",
            )
        },
    }
    (output / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["mandatory_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
