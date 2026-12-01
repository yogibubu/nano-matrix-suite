#!/usr/bin/env python3
"""Validate LOCK against the compact, provenance-checked Zenodo golden fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_rovib import (
    MHZ_TO_KELVIN,
    LAMRotationSurface,
    lam_rotation_transitions,
    solve_lam_rotation,
)


FIXTURE_SCHEMA = "matrix.lock.zenodo_golden.v1"
REPORT_SCHEMA = "matrix.lock.zenodo_intensity_validation.v2"
SIGNIFICANT_INTENSITY = 1.0e-9
FREQUENCY_TOLERANCE_MHZ = 1.0e-5
RELATIVE_STRENGTH_TOLERANCE = 1.0e-4
RELATIVE_INTENSITY_TOLERANCE = 1.0e-4
RELATIVE_PARTITION_TOLERANCE = 1.0e-10


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unpack_coefficients(entries: list[list[object]]) -> dict[int, np.ndarray]:
    return {
        int(harmonic): np.asarray(real) + 1j * np.asarray(imaginary)
        for harmonic, real, imaginary in entries
    }


def _evaluate(coefficients: dict[int, np.ndarray], grid: np.ndarray) -> np.ndarray:
    return np.real(
        sum(
            np.exp(1j * harmonic * grid).reshape(
                (-1,) + (1,) * np.ndim(coefficient)
            )
            * coefficient
            for harmonic, coefficient in coefficients.items()
        )
    )


def _surface(model: dict[str, object], doi: str) -> LAMRotationSurface:
    order = int(model["torsional_symmetry_order"])
    fourier_limit = int(model["fourier_limit"])
    grid_size = order * (2 * fourier_limit + 2)
    grid = np.arange(grid_size, dtype=float) * (2.0 * np.pi / grid_size)
    packed = model["coefficients"]
    coefficients = {
        name: _unpack_coefficients(packed[name]) for name in ("F", "b", "t", "V")
    }
    F = _evaluate(coefficients["F"], grid)
    b = _evaluate(coefficients["b"], grid)
    rho = b / F[:, None]
    total_inverse_inertia = _evaluate(coefficients["t"], grid)
    R = total_inverse_inertia - F[:, None, None] * rho[:, :, None] * rho[:, None, :]
    return LAMRotationSurface(
        coordinates=(grid,),
        potential_MHz=_evaluate(coefficients["V"], grid),
        F_MHz=F[:, None, None],
        rho=rho[:, :, None],
        R_MHz=R,
        periodic=(True,),
        torsional_symmetry_order=order,
        nuclear_spin_weights=tuple(
            float(value) for value in model["nuclear_spin_weights"]
        ),
        metadata={"reference_doi": doi},
    )


def _transition_key(row: dict[str, object]) -> tuple[object, ...]:
    return (
        row["tors_sym_l"],
        row["tors_sym_u"],
        int(row["Jl"]),
        int(row["alpha_l"]),
        int(row["Ju"]),
        int(row["alpha_u"]),
    )


def _maximum(values: np.ndarray) -> float:
    return float(np.max(values, initial=0.0))


def _model_checks(item: dict[str, object]) -> dict[str, bool]:
    return {
        "transition_coverage": (
            item["matched_significant_transition_count"]
            == item["reference_significant_transition_count"]
        ),
        "frequency": item["maximum_frequency_error_MHz"] < FREQUENCY_TOLERANCE_MHZ,
        "line_strength": (
            item["maximum_relative_line_strength_error"]
            < RELATIVE_STRENGTH_TOLERANCE
        ),
        "intensity": (
            item["maximum_relative_intensity_error"]
            < RELATIVE_INTENSITY_TOLERANCE
        ),
        "partition_function": (
            item["relative_partition_function_error"]
            < RELATIVE_PARTITION_TOLERANCE
        ),
    }


def validate_model(
    model: dict[str, object],
    *,
    doi: str,
    j_max: int,
    temperature_K: float,
    dipole_au: tuple[float, float, float],
    assembly_backend: str,
) -> dict[str, object]:
    order = int(model["torsional_symmetry_order"])
    contracted_count = int(model["contracted_states_per_sector"])
    surface = _surface(model, doi)
    result = solve_lam_rotation(
        surface,
        j_values=range(j_max + 1),
        lam_state_count=order * contracted_count,
        assembly_backend=assembly_backend,
        diagonalizer_backend="scipy",
    )
    rows = lam_rotation_transitions(
        surface,
        result,
        dipole_au=dipole_au,
        maximum_lam_parent=int(model["torsional_state_max"]),
        temperature_K=temperature_K,
    )

    reference = model["reference"]
    level_errors: dict[str, float] = {}
    for J in range(j_max + 1):
        for sector in range(order):
            key = f"J{J}_sector{sector}"
            expected = np.asarray(reference["levels_MHz"][key], dtype=float)
            actual = np.sort(
                [
                    level.energy_MHz
                    for level in result.blocks[J].levels
                    if level.symmetry_sector == sector
                ]
            )[: len(expected)]
            level_errors[key] = _maximum(np.abs(expected - actual))

    expected_rows = reference["transitions"]
    expected_significant_count = sum(
        float(row["Intensity"]) >= SIGNIFICANT_INTENSITY for row in expected_rows
    )
    expected_by_key = {_transition_key(row): row for row in expected_rows}
    actual_by_key = {_transition_key(row): row for row in rows}
    common = sorted(set(expected_by_key) & set(actual_by_key))
    frequency_errors = np.asarray(
        [
            abs(
                float(expected_by_key[key]["Frequency (MHz)"])
                - float(actual_by_key[key]["Frequency (MHz)"])
            )
            for key in common
        ]
    )
    significant = [
        key
        for key in common
        if float(expected_by_key[key]["Intensity"]) >= SIGNIFICANT_INTENSITY
    ]
    relative_intensity_errors = np.asarray(
        [
            abs(
                float(expected_by_key[key]["Intensity"])
                - float(actual_by_key[key]["Intensity"])
            )
            / float(expected_by_key[key]["Intensity"])
            for key in significant
        ]
    )
    relative_strength_errors = np.asarray(
        [
            abs(
                10.0 ** float(expected_by_key[key]["logS"])
                - float(actual_by_key[key]["Line strength"])
            )
            / (10.0 ** float(expected_by_key[key]["logS"]))
            for key in significant
        ]
    )
    beta = MHZ_TO_KELVIN / temperature_K
    partition = sum(
        level.spin_weight
        * (2 * J + 1)
        * np.exp(-(level.energy_MHz - result.ground_energy_MHz) * beta)
        for J, block in result.blocks.items()
        for level in block.levels
    )
    reference_partition = float(reference["partition_function"])
    return {
        "fourier_limit": int(model["fourier_limit"]),
        "contracted_states_per_sector": contracted_count,
        "grid_size": surface.grid_shape[0],
        "reference_transition_count": len(expected_rows),
        "reference_significant_transition_count": expected_significant_count,
        "lock_transition_count": len(rows),
        "matched_transition_count": len(common),
        "matched_significant_transition_count": len(significant),
        "significant_intensity_threshold": SIGNIFICANT_INTENSITY,
        "maximum_first_20_level_error_MHz": max(level_errors.values()),
        "maximum_frequency_error_MHz": _maximum(frequency_errors),
        "rms_frequency_error_MHz": float(
            np.sqrt(np.mean(frequency_errors**2)) if len(frequency_errors) else 0.0
        ),
        "maximum_relative_line_strength_error": _maximum(relative_strength_errors),
        "maximum_relative_intensity_error": _maximum(relative_intensity_errors),
        "reference_partition_function": reference_partition,
        "lock_partition_function": float(partition),
        "relative_partition_function_error": float(
            abs(partition - reference_partition) / reference_partition
        ),
        "reference_population_edge": float(reference["population_edge"]),
        "hermiticity_error_MHz": result.hermiticity_error_MHz,
        "assembly_backends": list(result.assembly_backends),
        "diagonalizer_backends": list(result.diagonalizer_backends),
        "level_errors_MHz": level_errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "fixture",
        type=Path,
        nargs="?",
        default=Path("tests/fixtures/lock/zenodo_23365308_reference.json"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--assembly-backend", choices=("auto", "python", "compiled"), default="auto"
    )
    arguments = parser.parse_args()
    fixture = json.loads(arguments.fixture.read_text())
    if fixture.get("schema") != FIXTURE_SCHEMA:
        raise ValueError(f"unsupported fixture schema: {fixture.get('schema')!r}")
    conditions = fixture["conditions"]
    j_max = int(conditions["J_max"])
    temperature = float(conditions["temperature_K"])
    dipole = tuple(float(value) for value in conditions["dipole_au"])
    doi = str(fixture["reference"]["doi"])
    models = {
        name: validate_model(
            model,
            doi=doi,
            j_max=j_max,
            temperature_K=temperature,
            dipole_au=dipole,
            assembly_backend=arguments.assembly_backend,
        )
        for name, model in fixture["models"].items()
    }
    report = {
        "schema": REPORT_SCHEMA,
        "reference": {
            **fixture["reference"],
            "fixture": arguments.fixture.name,
            "fixture_sha256": _sha256(arguments.fixture),
        },
        "conditions": conditions,
        "thresholds": {
            "significant_intensity": SIGNIFICANT_INTENSITY,
            "frequency_MHz": FREQUENCY_TOLERANCE_MHZ,
            "relative_line_strength": RELATIVE_STRENGTH_TOLERANCE,
            "relative_intensity": RELATIVE_INTENSITY_TOLERANCE,
            "relative_partition_function": RELATIVE_PARTITION_TOLERANCE,
        },
        "models": models,
    }
    for item in models.values():
        item["checks"] = _model_checks(item)
    report["status"] = (
        "pass"
        if all(all(item["checks"].values()) for item in models.values())
        else "fail"
    )
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(report, indent=2) + "\n")
    print(arguments.out)
    print(report["status"])
    if report["status"] == "fail":
        for name, item in models.items():
            failed = [check for check, passed in item["checks"].items() if not passed]
            if failed:
                print(f"{name}: failed checks: {', '.join(failed)}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
