#!/usr/bin/env python3
"""Validate LOCK against the six measured HO2 1_01 <- 0_00 components."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_ROVIB_SOURCE = _REPOSITORY_ROOT / "packages" / "matrix-rovib" / "src"
if str(_ROVIB_SOURCE) not in sys.path:
    sys.path.insert(0, str(_ROVIB_SOURCE))

from matrix_rovib import (  # noqa: E402
    ElectronSpin,
    NativeRotorParameters,
    NuclearSpin,
    SpinHyperfineModel,
    solve_spin_hyperfine_rotor,
    spin_hyperfine_transitions,
)


DEFAULT_FIXTURE = _REPOSITORY_ROOT / "tests" / "fixtures" / "lock" / "ho2_chance_1995.json"
DEFAULT_REPORT = (
    _REPOSITORY_ROOT / "docs" / "reports" / "lock_ho2_literature_validation_20261015.json"
)


def _state_key(state: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
    return tuple(int(state[name]) for name in ("N", "two_J", "two_F", "Ka", "Kc"))  # type: ignore[return-value]


def _line_key(line: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (
        (line.lower_N, line.lower_two_J, line.lower_two_F, line.lower_Ka, line.lower_Kc),
        (line.upper_N, line.upper_two_J, line.upper_two_F, line.upper_Ka, line.upper_Kc),
    )


def validate_ho2(fixture_path: Path = DEFAULT_FIXTURE) -> dict[str, Any]:
    """Return a deterministic observed-minus-calculated validation report."""
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    rotor = fixture["rotor"]
    parameters = NativeRotorParameters(
        A_MHz=float(rotor["A_MHz"]),
        B_MHz=float(rotor["B_MHz"]),
        C_MHz=float(rotor["C_MHz"]),
        quartic_MHz=tuple(float(value) for value in rotor["quartic_MHz"]),
        reduction=str(rotor["reduction"]),
        representation=str(rotor["representation"]),
    )
    spin = fixture["spin_hyperfine"]
    electron_data = spin["electron"]
    electron = ElectronSpin(
        two_S=int(electron_data["two_S"]),
        isotropic_spin_rotation_MHz=float(
            electron_data["isotropic_spin_rotation_MHz"]
        ),
        anisotropic_spin_rotation_tensor_MHz=tuple(
            float(value)
            for value in electron_data["anisotropic_spin_rotation_tensor_MHz"]
        ),
    )
    nuclei = tuple(
        NuclearSpin(
            label=str(item["label"]),
            two_I=int(item["two_I"]),
            fermi_contact_MHz=float(item["fermi_contact_MHz"]),
            electron_nuclear_dipolar_tensor_MHz=tuple(
                float(value)
                for value in item["electron_nuclear_dipolar_tensor_MHz"]
            ),
        )
        for item in spin["nuclei"]
    )
    result = solve_spin_hyperfine_rotor(
        parameters,
        SpinHyperfineModel(nuclei=nuclei, electron=electron),
        n_values=(0, 1),
        assembly_backend="compiled",
    )
    transitions = spin_hyperfine_transitions(
        result, fixture["transition"]["dipole_debye"]
    )
    calculated = {_line_key(line): line for line in transitions}
    comparisons: list[dict[str, Any]] = []
    for observed in fixture["transition"]["observed_lines"]:
        key = (_state_key(observed["lower"]), _state_key(observed["upper"]))
        if key not in calculated:
            raise RuntimeError(f"LOCK did not produce the assigned transition {key}")
        predicted = calculated[key]
        residual = predicted.frequency_MHz - float(observed["frequency_MHz"])
        comparisons.append(
            {
                "lower": observed["lower"],
                "upper": observed["upper"],
                "observed_MHz": observed["frequency_MHz"],
                "uncertainty_MHz": observed["uncertainty_MHz"],
                "calculated_MHz": predicted.frequency_MHz,
                "calculated_minus_observed_MHz": residual,
                "relative_intensity": predicted.relative_intensity,
            }
        )
    residuals = [float(item["calculated_minus_observed_MHz"]) for item in comparisons]
    rms = math.sqrt(math.fsum(value * value for value in residuals) / len(residuals))
    maximum = max(abs(value) for value in residuals)
    acceptance = fixture["acceptance"]
    passed = (
        rms <= float(acceptance["rms_residual_MHz_max"])
        and maximum <= float(acceptance["maximum_absolute_residual_MHz_max"])
    )
    return {
        "schema": "matrix.lock.literature_validation_result.v1",
        "molecule": fixture["molecule"],
        "electronic_state": fixture["electronic_state"],
        "reference": fixture["reference"],
        "fixture": str(fixture_path.relative_to(_REPOSITORY_ROOT)),
        "calculation": {
            "method": "direct prediction from published fitted constants",
            "fitted_by_lock": False,
            "assembly_backends": sorted({block.assembly_backend for block in result.blocks}),
            "diagonalizer_backends": sorted(
                {block.diagonalizer_backend for block in result.blocks}
            ),
            "maximum_hermiticity_error_MHz": result.maximum_hermiticity_error_MHz,
            "maximum_scaled_residual": result.maximum_scaled_residual,
        },
        "comparisons": comparisons,
        "metrics": {
            "line_count": len(comparisons),
            "rms_residual_MHz": rms,
            "maximum_absolute_residual_MHz": maximum,
        },
        "acceptance": acceptance,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--check", action="store_true", help="fail if an acceptance gate fails")
    args = parser.parse_args()
    report = validate_ho2(args.fixture.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print(f"passed: {report['passed']}")
    print(f"report: {args.output}")
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
