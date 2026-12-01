"""Certify the exact full-GFN2 endpoint in an atom-local hybrid basis.

The comparison keeps every GFN2 term and only changes the full-rank basis.
It checks the fixed-density Fock/energy identities and compares an analytic
dense gradient with finite differences of the independently iterated hybrid
SCF energy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR, _covalent_radii
from matrix_gfn2.dispersion import atm_three_body_energy_gradient_dense, d4_two_body
from matrix_gfn2.gradients import d4_coordination_number_jacobian
from matrix_gfn2.hamiltonian import repulsion_energy
from matrix_gfn2.hybrid_basis import build_hybrid_atomic_basis
from matrix_gfn2.hybrid_scc import HybridDenseSCC
from matrix_gfn2.hybrid_scf import full_gfn2_hybrid_fock_energy, run_hybrid_standard_scf
from matrix_gfn2.multipole import (
    anisotropic_energy_and_moment_potentials,
    prepare_pair_cumulative_multipole_operators,
)
from matrix_gfn2.scc import electronic_entropy_energy


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/reports/hybrid_gfn2_endpoint_20261003.json"
ENERGY_TOLERANCE = 1.0e-10
MIXER_TOLERANCE = 1.0e-8
FD_STEP_ANGSTROM = 1.0e-4


def _evaluate_hybrid(symbols: tuple[str, ...], coordinates_angstrom: np.ndarray,
                     bonds: tuple[tuple[int, int], ...]):
    calculator = GFN2Calculator(
        symbols,
        scf_convergence_mode="tblite",
        scf_energy_tolerance_hartree=ENERGY_TOLERANCE,
        scf_mixer_tolerance=MIXER_TOLERANCE,
        maximum_scf_iterations=250,
    )
    direct = calculator.evaluate(
        coordinates_angstrom,
        compute_bond_orders=False,
        collect_telemetry=False,
        retain_orbitals=True,
    )
    if not direct.converged or direct.orbital_state is None:
        raise RuntimeError("direct dense reference did not converge with the requested criteria")

    coordinates_bohr = coordinates_angstrom * ANGSTROM_TO_BOHR
    model = calculator._model(coordinates_bohr, relocate_basis=True)
    basis, overlap, dipole, second, core, partition, atom_parameters = model[:7]
    if dipole is not None and second is not None:
        raise RuntimeError("expected the complete pair-packed multipole path for this small system")
    operators = prepare_pair_cumulative_multipole_operators(
        calculator._post_scf_pair_integrals, coordinates_bohr, basis.spherical_atom,
    )
    local_basis = build_hybrid_atomic_basis(
        coordinates_angstrom,
        np.asarray(basis.spherical_atom),
        basis.spherical_shell,
        partition.orbital_shell,
        partition.reference_population,
        overlap,
        bonds,
    )
    hybrid_scc = HybridDenseSCC.from_ao(
        local_basis,
        operators,
        partition.orbital_shell,
        partition.reference_population,
        calculator._valence,
    )
    response = calculator.density_response_kernel(direct.orbital_state)
    density_hybrid = local_basis.transform_operator(np.asarray(direct.density))
    core_hybrid = local_basis.transform_operator(core)
    hybrid_shell_charges, hybrid_multipoles = hybrid_scc.observables(density_hybrid)
    callback = full_gfn2_hybrid_fock_energy(
        core_hybrid,
        hybrid_scc,
        response.shell_interaction,
        partition,
        coordinates_bohr,
        response.anisotropic_parameters,
        response.anisotropic_geometry,
        response.d4_prepared,
        response.d4_parameters,
        response.d4_coordination,
        response.d4_models,
    )

    hybrid_result = run_hybrid_standard_scf(
        hybrid_scc.overlap,
        density_hybrid,
        int(round(sum(partition.reference_population) - calculator.charge)),
        callback,
        multiplicity=calculator.multiplicity,
        temperature_kelvin=calculator.temperature_kelvin,
        density_tolerance=MIXER_TOLERANCE,
        energy_tolerance=ENERGY_TOLERANCE,
        maximum_iterations=calculator.maximum_scf_iterations,
    )
    if not hybrid_result.converged:
        raise RuntimeError("hybrid full-GFN2 SCF did not converge with the requested criteria")

    neutral_d4 = d4_two_body(
        coordinates_bohr,
        np.zeros(len(symbols)),
        response.d4_coordination,
        response.d4_models,
        response.d4_parameters,
        prepared=response.d4_prepared,
    )
    radii = _covalent_radii()
    coordination_jacobian = d4_coordination_number_jacobian(
        calculator.atomic_numbers,
        coordinates_bohr,
        radii,
        calculator._electronegativities,
    )
    atm = atm_three_body_energy_gradient_dense(
        coordinates_bohr,
        neutral_d4,
        coordination_jacobian,
        s9=response.d4_parameters.s9,
        a1=response.d4_parameters.a1,
        a2=response.d4_parameters.a2,
    )
    alpha = 0.5 * hybrid_result.occupations
    beta = alpha
    total_energy = (
        hybrid_result.energy
        + repulsion_energy(calculator.atomic_numbers, coordinates_bohr, atom_parameters)
        + atm.energy_hartree
        + electronic_entropy_energy(alpha, beta, calculator.temperature_kelvin)
    )

    # Full endpoint checks at the converged dense density, before hybrid relaxation.
    ao_fock, _ = calculator._fixed_density_fock_for_validation(
        coordinates_bohr, np.asarray(direct.density),
    )
    shell_potential = response._shell_potential(response.reference_shell_charges)
    _, charge_potential, dipole_potential, quadrupole_potential = (
        anisotropic_energy_and_moment_potentials(
            response.reference_multipoles,
            coordinates_bohr,
            response.anisotropic_parameters,
            geometry=response.anisotropic_geometry,
        )
    )
    d4 = response._d4(response.reference_multipoles.charges)
    fock_hybrid = hybrid_scc.fock(
        core_hybrid,
        shell_potential,
        charge_potential,
        dipole_potential,
        quadrupole_potential,
        d4.charge_derivative_hartree,
    )
    fock_covariance_error = float(np.max(np.abs(
        fock_hybrid - local_basis.transform_operator(np.asarray(ao_fock))
    )))
    callback_energy_at_dense_density = float(callback(density_hybrid)[1])
    hybrid_final_fock, _ = callback(hybrid_result.density)
    ao_commutator = (
        np.asarray(ao_fock) @ np.asarray(direct.density) @ overlap
        - overlap @ np.asarray(direct.density) @ np.asarray(ao_fock)
    )
    hybrid_commutator = (
        hybrid_final_fock @ hybrid_result.density @ hybrid_scc.overlap
        - hybrid_scc.overlap @ hybrid_result.density @ hybrid_final_fock
    )

    return {
        "dense_energy_hartree": float(direct.energy_hartree),
        "hybrid_energy_hartree": float(total_energy),
        "energy_error_hartree": float(total_energy - direct.energy_hartree),
        "dense_iterations": int(direct.iterations),
        "hybrid_iterations": int(hybrid_result.iterations),
        "hybrid_density_residual_max": float(hybrid_result.density_residual),
        "hybrid_energy_residual_hartree": float(hybrid_result.energy_residual),
        "hybrid_density_max_difference_from_dense_seed": float(np.max(np.abs(
            hybrid_result.density - density_hybrid
        ))),
        "fock_covariance_max_error_hartree": fock_covariance_error,
        "shell_charge_max_difference_electron": float(np.max(np.abs(
            hybrid_shell_charges - response.reference_shell_charges
        ))),
        "atomic_charge_max_difference_electron": float(np.max(np.abs(
            hybrid_multipoles.charges - response.reference_multipoles.charges
        ))),
        "atomic_dipole_max_difference_bohr_electron": float(np.max(np.abs(
            hybrid_multipoles.dipoles_bohr - response.reference_multipoles.dipoles_bohr
        ))),
        "atomic_quadrupole_max_difference_bohr2_electron": float(np.max(np.abs(
            hybrid_multipoles.quadrupoles_bohr2 - response.reference_multipoles.quadrupoles_bohr2
        ))),
        "dense_fock_commutator_max": float(np.max(np.abs(ao_commutator))),
        "hybrid_fock_commutator_max": float(np.max(np.abs(hybrid_commutator))),
        "hybrid_electronic_energy_at_dense_density_hartree": callback_energy_at_dense_density,
        "dense_analytic_gradient_hartree_per_bohr": np.asarray(
            direct.gradient_hartree_per_bohr
        ),
        "hybrid_total_energy_hartree": float(total_energy),
        "hybrid_basis_orthogonality_error": float(max(
            np.max(np.abs(block.T @ block - np.eye(len(block))))
            for block in local_basis.blocks
        )),
    }


def _systems():
    tetrahedral = np.asarray((
        (-1.0 / 3.0, np.sqrt(8.0 / 9.0), 0.0),
        (-1.0 / 3.0, -np.sqrt(2.0 / 9.0), np.sqrt(2.0 / 3.0)),
        (-1.0 / 3.0, -np.sqrt(2.0 / 9.0), -np.sqrt(2.0 / 3.0)),
    ))
    ethane = np.vstack((
        np.asarray((0.0, 0.0, 0.0)),
        np.asarray((1.54, 0.0, 0.0)),
        1.09 * tetrahedral,
        np.asarray((1.54, 0.0, 0.0)) + 1.09 * tetrahedral * np.asarray((-1.0, 1.0, 1.0)),
    ))
    return (
        ("water", ("O", "H", "H"),
         np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239987, 0.927297, 0.0))),
         ((0, 1), (0, 2))),
        ("ethane", ("C", "C", "H", "H", "H", "H", "H", "H"), ethane,
         ((0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7))),
    )


def main():
    cases = []
    for name, symbols, geometry, bonds in _systems():
        central = _evaluate_hybrid(symbols, geometry, bonds)
        analytic = central.pop("dense_analytic_gradient_hartree_per_bohr")
        central_energy = central.pop("hybrid_total_energy_hartree")
        gradients_fd = np.zeros_like(geometry)
        displaced_energies = []
        for atom in range(len(symbols)):
            for axis in range(3):
                pair = []
                for sign in (1.0, -1.0):
                    displaced = geometry.copy()
                    displaced[atom, axis] += sign * FD_STEP_ANGSTROM
                    value = _evaluate_hybrid(symbols, displaced, bonds)
                    pair.append(value["hybrid_total_energy_hartree"])
                gradients_fd[atom, axis] = (
                    pair[0] - pair[1]
                ) / (2.0 * FD_STEP_ANGSTROM * ANGSTROM_TO_BOHR)
                displaced_energies.append({
                    "atom_zero_based": atom,
                    "axis": "xyz"[axis],
                    "plus_energy_hartree": pair[0],
                    "minus_energy_hartree": pair[1],
                    "finite_difference_hartree_per_bohr": float(gradients_fd[atom, axis]),
                    "dense_analytic_hartree_per_bohr": float(analytic[atom, axis]),
                    "absolute_error_hartree_per_bohr": float(
                        abs(gradients_fd[atom, axis] - analytic[atom, axis])
                    ),
                })
        gradient_error = gradients_fd - analytic
        cases.append({
            "name": name,
            "system": {"symbols": symbols, "coordinates_angstrom": geometry.tolist(), "bonds": bonds},
            "central": central,
            "central_hybrid_energy_hartree": central_energy,
            "gradient_check": {
                "max_error_hartree_per_bohr": float(np.max(np.abs(gradient_error))),
                "rms_error_hartree_per_bohr": float(np.sqrt(np.mean(gradient_error**2))),
                "components": displaced_energies,
            },
        })
    report = {
        "status": "complete",
        "convergence": {
            "energy_tolerance_hartree": ENERGY_TOLERANCE,
            "direct_mixer_tolerance": MIXER_TOLERANCE,
            "hybrid_max_density_element_tolerance": MIXER_TOLERANCE,
            "maximum_iterations": 250,
            "finite_difference_step_angstrom": FD_STEP_ANGSTROM,
        },
        "endpoint": "complete GFN2 functional; only an atom-local orthogonal basis transformation is applied",
        "systems": cases,
        "limitations": [
        "two small molecules at one geometry each",
            "hybrid SCF uses a maximum-element density residual while the direct solver uses its native SCC mixer residual",
            "this certifies the exact endpoint basis representation, not a finite interfragment approximation",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(REPORT),
        "systems": [{
            "name": case["name"],
            "energy_error_hartree": case["central"]["energy_error_hartree"],
            "fock_error_hartree": case["central"]["fock_covariance_max_error_hartree"],
            "gradient_error_max_hartree_per_bohr": case[
                "gradient_check"]["max_error_hartree_per_bohr"],
        } for case in cases],
    }))


if __name__ == "__main__":
    main()
