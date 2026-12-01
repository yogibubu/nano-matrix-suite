#!/usr/bin/env python3
"""Perform the weighted LOCK fit of the assigned HO2 literature subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


_ROOT = Path(__file__).resolve().parents[2]
_ROVIB = _ROOT / "packages" / "matrix-rovib" / "src"
if str(_ROVIB) not in sys.path:
    sys.path.insert(0, str(_ROVIB))

from matrix_rovib import (  # noqa: E402
    ElectronSpin,
    NativeRotorParameters,
    NuclearSpin,
    SpinHyperfineModel,
    fit_assigned_spectrum,
)


DEFAULT_DATA = _ROOT / "tests/fixtures/lock/ho2_chance_1995.json"
DEFAULT_REQUEST = _ROOT / "tests/fixtures/lock/ho2_chance_1995_fit.json"
DEFAULT_OUTPUT = _ROOT / "docs/reports/lock_ho2_literature_fit_20261015.json"


def fit_ho2(data_path: Path = DEFAULT_DATA, request_path: Path = DEFAULT_REQUEST):
    data = json.loads(data_path.read_text(encoding="utf-8"))
    request = json.loads(request_path.read_text(encoding="utf-8"))
    rotor = data["rotor"]
    parameters = NativeRotorParameters(
        rotor["A_MHz"],
        rotor["B_MHz"],
        rotor["C_MHz"],
        tuple(rotor["quartic_MHz"]),
        reduction=rotor["reduction"],
        representation=rotor["representation"],
    )
    electron_data = data["spin_hyperfine"]["electron"]
    nucleus_data = data["spin_hyperfine"]["nuclei"][0]
    model = SpinHyperfineModel(
        electron=ElectronSpin(
            electron_data["two_S"],
            electron_data["isotropic_spin_rotation_MHz"],
            tuple(electron_data["anisotropic_spin_rotation_tensor_MHz"]),
        ),
        nuclei=(
            NuclearSpin(
                nucleus_data["label"],
                nucleus_data["two_I"],
                fermi_contact_MHz=nucleus_data["fermi_contact_MHz"],
                electron_nuclear_dipolar_tensor_MHz=tuple(
                    nucleus_data["electron_nuclear_dipolar_tensor_MHz"]
                ),
            ),
        ),
    )
    result = fit_assigned_spectrum(parameters, model, request)
    payload = result.to_dict()
    payload["validation"] = {
        "molecule": data["molecule"],
        "electronic_state": data["electronic_state"],
        "reference": data["reference"],
        "scope": "weighted fit of the six assigned 1_01 <- 0_00 components",
        "limitation": "three identifiable combinations are varied; all other published constants are fixed",
        "is_actual_fit": True,
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = fit_ho2(args.data.resolve(), args.request.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2))
    print(f"status: {payload['status']}")
    print(f"report: {args.output}")
    return int(args.check and not payload["success"])


if __name__ == "__main__":
    raise SystemExit(main())
