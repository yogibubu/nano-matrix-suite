#!/usr/bin/env python3
"""Assemble the molecular FAST_TDA derivative and response qualification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SCHEMA = "matrix.fast_tda.molecular_qualification.v1"
ROOT = Path(__file__).resolve().parents[2]

CLOSED_SHELL_CASES = {
    "water": (
        ("O", "H", "H"),
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
    ),
    "ethylene": (
        ("C", "C", "H", "H", "H", "H"),
        (
            (-0.67, 0.0, 0.0),
            (0.67, 0.0, 0.0),
            (-1.23, 0.93, 0.0),
            (-1.23, -0.93, 0.0),
            (1.23, 0.93, 0.0),
            (1.23, -0.93, 0.0),
        ),
    ),
}


def _closed_shell_response(
    atoms: tuple[str, ...], coordinates: np.ndarray
) -> tuple[float, object]:
    from matrix_gfn2 import (
        GFN2Calculator,
        grimme_xtb_stda,
        molecular_dipole_mo,
        sparse_configuration_dipole,
        tda_two_photon_response,
    )

    state = GFN2Calculator(atoms, temperature_kelvin=0.0).evaluate(
        coordinates,
        retain_orbitals=True,
        compute_cm5=False,
        compute_bond_orders=False,
    ).orbital_state
    if state is None:
        raise RuntimeError("closed-shell molecular qualification lacks orbitals")
    excited = grimme_xtb_stda(state, roots=10000, spectral_range_ev=30.0)
    if excited.amplitudes.shape[0] != excited.amplitudes.shape[1]:
        raise RuntimeError("molecular qualification requires the complete selected space")
    hamiltonian = (
        excited.amplitudes.T
        @ np.diag(excited.excitation_energies_hartree)
        @ excited.amplitudes
    )
    dipole = sparse_configuration_dipole(
        excited.occupied_orbitals,
        excited.virtual_orbitals,
        molecular_dipole_mo(state),
    )
    response = tda_two_photon_response(
        lambda vector: hamiltonian @ vector,
        dipole,
        excited.amplitudes[0],
        float(excited.excitation_energies_hartree[0]),
        hamiltonian_diagonal_hartree=np.diag(hamiltonian),
        damping_hartree=0.005,
        target_state=0,
    )
    return float(excited.excitation_energies_hartree[0]), response


def _closed_shell_record(name: str) -> dict[str, object]:
    atoms, raw_coordinates = CLOSED_SHELL_CASES[name]
    coordinates = np.asarray(raw_coordinates, dtype=float)
    angle = 0.41
    rotation = np.asarray(
        (
            (np.cos(angle), -np.sin(angle), 0.0),
            (np.sin(angle), np.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    energy, response = _closed_shell_response(atoms, coordinates)
    translated_energy, translated = _closed_shell_response(
        atoms, coordinates + np.asarray((2.1, -1.4, 0.7))
    )
    rotated_energy, rotated = _closed_shell_response(atoms, coordinates @ rotation.T)
    expected_rotated = rotation @ response.transition_tensor_au @ rotation.T
    tensor_covariance = min(
        float(np.max(np.abs(rotated.transition_tensor_au - expected_rotated))),
        float(np.max(np.abs(rotated.transition_tensor_au + expected_rotated))),
    )
    return {
        "system": name,
        "atoms": len(atoms),
        "target_energy_hartree": energy,
        "damping_hartree_hwhm": response.damping_hartree,
        "two_photon_strength_au": response.isotropic_strength_au,
        "maximum_response_residual": float(
            np.max(response.response_residual_norms)
        ),
        "translation": {
            "energy_residual_hartree": abs(translated_energy - energy),
            "strength_residual_au": abs(
                translated.isotropic_strength_au - response.isotropic_strength_au
            ),
        },
        "rotation": {
            "energy_residual_hartree": abs(rotated_energy - energy),
            "strength_residual_au": abs(
                rotated.isotropic_strength_au - response.isotropic_strength_au
            ),
            "tensor_covariance_residual_au": tensor_covariance,
            "gauge_policy": "minimum over the physically arbitrary target-root sign",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/science/data/fast-tda-molecular-qualification-v1.json"),
    )
    arguments = parser.parse_args()
    open_shell = json.loads(
        (ROOT / "docs/science/data/sf-tda-meci-qualification-v1.json").read_text(
            encoding="utf-8"
        )
    )
    external = json.loads(
        (ROOT / "docs/science/data/matrix-sf-tda-parity-v1.json").read_text(
            encoding="utf-8"
        )
    )
    two_photon = json.loads(
        (ROOT / "docs/science/data/tda-two-photon-qualification-v1.json").read_text(
            encoding="utf-8"
        )
    )
    document = {
        "schema": SCHEMA,
        "coverage": {
            "closed_shell": "molecular energies and damped two-photon response",
            "open_shell": (
                "molecular SF-TDA energies, analytic gradients, directional Hessian "
                "references, interstate derivatives, and MECI optimization"
            ),
        },
        "closed_shell": [
            _closed_shell_record(name) for name in CLOSED_SHELL_CASES
        ],
        "open_shell": {
            "external_energy_cases": len(external["cases"]),
            "external_energy_roots": sum(
                int(item["compared_roots"]) for item in external["cases"]
            ),
            "external_energy_parity_passed": bool(external["passed"]),
            "derivative_corpus": open_shell["corpus"],
            "operator_coupling_finite_difference": open_shell[
                "operator_coupling_finite_difference"
            ],
            "meci_corpus": open_shell["meci_corpus"],
        },
        "dense_oracles": {
            "undamped_two_photon": two_photon["dense_parity"],
            "damped_two_photon": two_photon["damped_dense_parity"],
        },
        "limitations": {
            "external_analytic_nonadiabatic_coupling": (
                "unavailable in the external Grimme sTDA program"
            ),
            "molecular_hessian_reference": (
                "directional second derivatives from analytic-gradient differences "
                "are cross-checked against energy differences; the fully analytic "
                "Hessian action has its independent kernel-level finite-difference oracle"
            ),
        },
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
