"""Decompose the archived H2O2 OO second-order IR correction without QM."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_trinity import SonicPropertyDerivatives, SonicVPT2Input, solve_sonic_gvpt2
from matrix_trinity.gvpt2_spectroscopy import (
    IR_TRANSITION_FACTOR, _curvilinear_basis_moments_by_order,
    sonic_gvpt2_spectrum,
)


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "analytic_dipole_field.npz"
REPORT = ROOT / "oo_second_order_diagnostic.json"
FIELD_NAMES = (
    "harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
    "metric_first_sonic", "metric_second_sonic", "pseudopotential_cm",
)
PERTURBATIONS = (
    "cubic_sonic", "quartic_sonic", "metric_first_sonic", "metric_second_sonic",
)


def analyze_side(saved: np.lib.npyio.NpzFile, side: str) -> dict:
    source = {name: np.asarray(saved[f"{side}_{name}"]) for name in FIELD_NAMES}
    properties = {
        name: np.asarray(saved[f"{side}_dipole_{name}"])
        for name in ("first", "second", "third")
    }
    field = SonicVPT2Input(**source)
    solution = solve_sonic_gvpt2(field, max_quanta=2, max_states=30,
                                resonance_policy="none")
    dipole = SonicPropertyDerivatives(**properties)
    spectrum = sonic_gvpt2_spectrum(
        solution, field=field, dipole=dipole, transition_order="second")
    state = (0, 1, 0, 0, 0, 0)
    index = spectrum.states.index(state)
    m0, m1, m2 = np.asarray(spectrum.dipole_moment_orders_au)[:, index]
    prefactor = IR_TRANSITION_FACTOR * spectrum.transition_energies_cm[index]

    def selected_property(*active: str) -> SonicPropertyDerivatives:
        return SonicPropertyDerivatives(**{
            name: properties[name] if name in active else np.zeros_like(properties[name])
            for name in properties
        })

    def contribution(property_ranks: tuple[str, ...], perturbations: tuple[str, ...]) -> float:
        selected_field = SonicVPT2Input(**{
            name: source[name] if name not in PERTURBATIONS or name in perturbations
                  else np.zeros_like(source[name])
            for name in FIELD_NAMES
        })
        selected = selected_property(*property_ranks)
        moment = _curvilinear_basis_moments_by_order(
            solution, selected, 3, selected_field)[2][index]
        return float(2 * prefactor * np.dot(m0, moment))

    by_dipole_rank = {
        rank: contribution((rank,), PERTURBATIONS)
        for rank in properties
    }
    by_hamiltonian_term = {
        "F4": contribution(("first",), ("quartic_sonic",)),
        "G2": contribution(("first",), ("metric_second_sonic",)),
        "F3_squared": contribution(("first",), ("cubic_sonic",)),
        "G1_squared": contribution(("first",), ("metric_first_sonic",)),
        "D2_times_F3": contribution(("second",), ("cubic_sonic",)),
        "D2_times_G1": contribution(("second",), ("metric_first_sonic",)),
    }
    both = contribution(("first",), ("cubic_sonic", "metric_first_sonic"))
    by_hamiltonian_term["F3_times_G1"] = (
        both - by_hamiltonian_term["F3_squared"]
        - by_hamiltonian_term["G1_squared"]
    )
    d1_sum = sum(by_hamiltonian_term[name] for name in
                 ("F4", "G2", "F3_squared", "G1_squared", "F3_times_G1"))
    d2_sum = by_hamiltonian_term["D2_times_F3"] + by_hamiltonian_term["D2_times_G1"]
    if abs(d1_sum - by_dipole_rank["first"]) > 1e-9:
        raise AssertionError("D1 mechanical decomposition does not close")
    if abs(d2_sum - by_dipole_rank["second"]) > 1e-9:
        raise AssertionError("D2 mechanical decomposition does not close")
    if abs(sum(by_dipole_rank.values())
           - float(spectrum.ir_intensity_orders_km_mol[2, index])) > 1e-9:
        raise AssertionError("second-order intensity decomposition does not close")
    return {
        "fundamental_cm": float(spectrum.transition_energies_cm[index]),
        "intensity_km_mol": float(spectrum.ir_intensities_km_mol[index]),
        "intensity_orders_km_mol": np.asarray(
            spectrum.ir_intensity_orders_km_mol[:, index]).tolist(),
        "moment_orders_au": np.stack((m0, m1, m2)).tolist(),
        "second_order_by_dipole_rank_km_mol": by_dipole_rank,
        "second_order_by_hamiltonian_term_km_mol": by_hamiltonian_term,
    }


def run() -> dict:
    with np.load(ARCHIVE) as saved:
        sides = {side: analyze_side(saved, side) for side in ("esalci", "esalcc")}
    report = {
        "schema": "matrix.trinity.h2o2_oo_second_order_diagnostic.v1",
        "source": str(ARCHIVE),
        "electronic_calculations": 0,
        "interpretation": (
            "Exact additive decomposition of the second-order intensity coefficient "
            "for the archived semidiagonal fields; F3-G1 cross term obtained by "
            "inclusion-exclusion. Full intensity also includes higher products of "
            "the truncated transition moment."
        ),
        **sides,
        "esalcc_minus_esalci_intensity_km_mol": (
            sides["esalcc"]["intensity_km_mol"]
            - sides["esalci"]["intensity_km_mol"]
        ),
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
