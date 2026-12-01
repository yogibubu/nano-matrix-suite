"""NN-xTB container tests independent of the provisional trained model."""

import struct
import os
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from matrix_gfn2 import (
    GFN2Calculator, NNXTBOverlay, harmonic_analysis, numerical_hessian, optimize_geometry,
    read_gfn2nn_header,
)
from matrix_gfn2.parameters import load_gfn2_parameters
from matrix_gfn2.basis import (
    ContractedGaussian, atomic_multipole_integrals,
    contracted_multipole_exponent_derivatives,
    contracted_multipole_exponent_center_derivatives,
    contracted_multipole_exponent_second_derivatives,
)
from matrix_gfn2.sto import slater_to_gaussians
from matrix_gfn2.molecular_basis import build_molecular_basis
from matrix_gfn2.calculator import _shell_partition
from matrix_gfn2.hamiltonian import (
    AtomParameters, OrbitalParameters, coordination_numbers,
    extended_hueckel_hamiltonian, extended_hueckel_hamiltonian_derivative,
    repulsion_energy, repulsion_energy_sparse,
)
from matrix_gfn2.multipole import (
    dense_scc_observables, prepare_pair_cumulative_multipole_operators,
)
from matrix_gfn2.gradients import (
    coordination_number_jacobian, repulsion_gradient,
    repulsion_gradient_sparse, repulsion_hessian_vector_product_sparse,
    frozen_charge_scc_gradient, frozen_charge_scc_hessian_vector_product,
)
from matrix_gfn2.nn_xtb import _MATRIX_SHIFT_FACTORS
from matrix_gfn2.nn_xtb_parameters import (
    analytic_aes_head_adjoints, analytic_aes_parameter_moment_potential_direction,
    analytic_aes_head_adjoint_directional,
    analytic_h0_head_adjoints,
    analytic_h0_head_adjoint_directional,
    analytic_h0_head_density_response_adjoints,
    analytic_repulsion_head_adjoints, analytic_repulsion_head_adjoint_directional,
    analytic_scc_hardness_head_adjoints, analytic_scc_parameter_fock_direction,
    analytic_scc_head_adjoint_directional,
    analytic_third_order_head_adjoints,
    build_nn_parameter_state,
)
from matrix_gfn2.parameters import EV_PER_HARTREE
from matrix_gfn2.scc import ShellPartition, shell_charges, shell_interaction_matrix, monopole_energy, monopole_fock
from matrix_gfn2.dispersion import (
    D4Parameters, atm_three_body_energy_charge_derivative_dense,
    atm_three_body_charge_hessian_dense,
    atm_three_body_energy, d4_global_parameter_partials_dense,
    d4_global_parameter_charge_potential_direction_dense,
    d4_global_parameter_second_direction_dense,
    d4_global_head_adjoint_direction_dense,
    d4_two_body, prepare_d4_geometry,
    d4_charge_potential_geometry_direction_dense,
)


@pytest.mark.parametrize("angular", [(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0)])
def test_analytic_sto_exponent_multipole_derivatives(angular):
    quantum_l = sum(angular)
    principal = 3 if quantum_l == 2 else 2
    left_center = (0.1, -0.2, 0.3)
    right_center = (1.2, 0.4, -0.5)

    def orbital(center, zeta):
        return ContractedGaussian(
            center, angular, slater_to_gaussians(3, principal, quantum_l, zeta),
            0, f"{principal}{'spd'[quantum_l]}", zeta,
        )

    def moments(left_zeta, right_zeta):
        left = orbital(left_center, left_zeta)
        right = orbital(right_center, right_zeta)
        overlap, dipole, second = atomic_multipole_integrals((left, right))
        return np.concatenate((
            overlap[1, :1], dipole[:, 1, 0], second[:, :, 1, 0].ravel(),
        ))

    left = orbital(left_center, 1.3)
    right = orbital(right_center, 1.7)
    _, bra, ket = contracted_multipole_exponent_derivatives(left, right)
    step = 1.0e-5
    bra_fd = (moments(1.3 + step, 1.7) - moments(1.3 - step, 1.7)) / (2 * step)
    ket_fd = (moments(1.3, 1.7 + step) - moments(1.3, 1.7 - step)) / (2 * step)
    np.testing.assert_allclose(bra, bra_fd, atol=2.0e-9, rtol=2.0e-7)
    np.testing.assert_allclose(ket, ket_fd, atol=2.0e-9, rtol=2.0e-7)
    self_values, self_bra, self_ket = contracted_multipole_exponent_derivatives(left, left)
    np.testing.assert_allclose(self_values[0], 1.0, atol=2.0e-14)
    np.testing.assert_allclose(self_bra[0] + self_ket[0], 0.0, atol=2.0e-14)


@pytest.mark.parametrize("angular", [(0, 0, 0), (1, 0, 0), (2, 0, 0)])
def test_analytic_sto_exponent_second_multipole_derivatives(angular):
    def orbital(center, zeta, shape):
        angular_l = sum(shape)
        n = 3 if angular_l == 2 else 2
        return ContractedGaussian(
            center, shape, slater_to_gaussians(3, n, angular_l, zeta),
            0, f"{n}{'spd'[angular_l]}", zeta,
        )

    left_center = (0.1, -0.2, 0.3)
    right_center = (1.2, 0.4, -0.5)
    left = orbital(left_center, 1.3, angular)
    right = orbital(right_center, 1.7, (0, 0, 0))
    bb, bk, kk = contracted_multipole_exponent_second_derivatives(left, right)
    step = 1.0e-4

    def first(left_zeta, right_zeta):
        bra = orbital(left_center, left_zeta, angular)
        ket = orbital(right_center, right_zeta, (0, 0, 0))
        return contracted_multipole_exponent_derivatives(bra, ket)[1:]

    upper, lower = first(1.3 + step, 1.7), first(1.3 - step, 1.7)
    np.testing.assert_allclose(bb, (upper[0] - lower[0]) / (2 * step), atol=2.0e-8, rtol=2.0e-5)
    np.testing.assert_allclose(bk, (upper[1] - lower[1]) / (2 * step), atol=2.0e-8, rtol=2.0e-5)
    upper, lower = first(1.3, 1.7 + step), first(1.3, 1.7 - step)
    np.testing.assert_allclose(kk, (upper[1] - lower[1]) / (2 * step), atol=2.0e-8, rtol=2.0e-5)
    # A normalized self-overlap has exactly zero second total derivative.
    self_bb, self_bk, self_kk = contracted_multipole_exponent_second_derivatives(left, left)
    np.testing.assert_allclose(self_bb[0] + 2 * self_bk[0] + self_kk[0], 0.0, atol=2.0e-12)


@pytest.mark.parametrize("angular", [(0, 0, 0), (1, 0, 0), (2, 0, 0)])
def test_analytic_sto_exponent_center_multipole_derivatives(angular):
    def orbital(center, zeta, shape):
        angular_l = sum(shape)
        n = 3 if angular_l == 2 else 2
        return ContractedGaussian(
            tuple(center), shape, slater_to_gaussians(3, n, angular_l, zeta),
            0, f"{n}{'spd'[angular_l]}", zeta,
        )

    left_center = np.array([0.1, -0.2, 0.3])
    right_center = np.array([1.2, 0.4, -0.5])
    shape_right = (0, 0, 0)
    left = orbital(left_center, 1.3, angular)
    right = orbital(right_center, 1.7, shape_right)
    mixed = contracted_multipole_exponent_center_derivatives(left, right)
    step = 1.0e-5
    for centre in range(2):
        for axis in range(3):
            delta = np.zeros(3)
            delta[axis] = step
            if centre == 0:
                upper = (orbital(left_center + delta, 1.3, angular), right)
                lower = (orbital(left_center - delta, 1.3, angular), right)
            else:
                upper = (left, orbital(right_center + delta, 1.7, shape_right))
                lower = (left, orbital(right_center - delta, 1.7, shape_right))
            upper_first = contracted_multipole_exponent_derivatives(*upper)[1:]
            lower_first = contracted_multipole_exponent_derivatives(*lower)[1:]
            for exponent in range(2):
                np.testing.assert_allclose(
                    mixed[2 * exponent + centre][:, axis],
                    (upper_first[exponent] - lower_first[exponent]) / (2 * step),
                    atol=3.0e-8, rtol=3.0e-6,
                )
    self_mixed = contracted_multipole_exponent_center_derivatives(left, left)
    np.testing.assert_allclose(
        sum(component[0] for component in self_mixed),
        0.0, atol=2.0e-11,
    )


def test_d4_charge_potential_geometry_direction_includes_atm():
    calculator = GFN2Calculator(["O", "H", "H"])
    xyz = np.array([
        [0.0, 0.0, 0.0], [1.45, 0.0, 1.0], [-1.45, 0.0, 1.0],
    ])
    direction = np.array([
        [0.02, -0.03, 0.01], [-0.04, 0.01, 0.03], [0.01, 0.02, -0.02],
    ])
    charge = np.array([-0.4, 0.2, 0.2])
    cn = np.array([1.8, 0.95, 0.95])
    cn_direction = np.array([0.02, -0.03, 0.01])
    models = calculator._d4_models
    parameters = calculator._d4_parameters
    analytic = d4_charge_potential_geometry_direction_dense(
        xyz, direction, charge, cn, cn_direction, models, parameters,
    )

    def potential(geometry, coordination):
        pair = d4_two_body(
            geometry, charge, coordination, models, parameters,
            prepared=prepare_d4_geometry(geometry, coordination, models, parameters),
        )
        _, atm = atm_three_body_energy_charge_derivative_dense(
            geometry, charge, coordination, models, parameters, pair,
        )
        return pair.charge_derivative_hartree + atm

    step = 1.0e-4
    reference = (
        potential(xyz + step * direction, cn + step * cn_direction)
        - potential(xyz - step * direction, cn - step * cn_direction)
    ) / (2 * step)
    np.testing.assert_allclose(analytic, reference, atol=2.0e-8, rtol=2.0e-5)


def test_d4_global_parameter_partials_match_frozen_charge_energy_differences():
    calculator = GFN2Calculator(["O", "H", "H"])
    positions = np.array([
        [0.0, 0.0, 0.0], [1.45, 0.0, 1.0], [-1.45, 0.0, 1.0],
    ])
    charges = np.array([-0.4, 0.2, 0.2])
    cn = np.array([1.8, 0.95, 0.95])
    models = calculator._d4_models
    parameters = calculator._d4_parameters
    prepared = prepare_d4_geometry(positions, cn, models, parameters)
    pair = d4_two_body(positions, charges, cn, models, parameters, prepared=prepared)
    analytic = d4_global_parameter_partials_dense(positions, pair, parameters, prepared)

    def energy(trial):
        geometry = prepare_d4_geometry(positions, cn, models, trial)
        two_body = d4_two_body(positions, charges, cn, models, trial, prepared=geometry)
        return two_body.energy_hartree + atm_three_body_energy(
            positions, two_body.c6, two_body.c8,
            s9=trial.s9, a1=trial.a1, a2=trial.a2,
        )

    step = 1.0e-5
    for name, value in analytic.items():
        upper = energy(replace(parameters, **{name: getattr(parameters, name) + step}))
        lower = energy(replace(parameters, **{name: getattr(parameters, name) - step}))
        np.testing.assert_allclose(value, (upper - lower) / (2.0 * step), atol=1.0e-9, rtol=2.0e-6)


def test_d4_parameter_charge_potential_direction_includes_atm():
    calculator = GFN2Calculator(["O", "H", "H"])
    positions = np.array([
        [0.0, 0.0, 0.0], [1.45, 0.0, 1.0], [-1.45, 0.0, 1.0],
    ])
    charges = np.array([-0.4, 0.2, 0.2])
    cn = np.array([1.8, 0.95, 0.95])
    models = calculator._d4_models
    parameters = calculator._d4_parameters
    pair = d4_two_body(positions, charges, cn, models, parameters)
    direction = {"a1": 0.04, "a2": -0.03, "s8": 0.07, "s9": 0.09}
    analytic = d4_global_parameter_charge_potential_direction_dense(
        positions, charges, cn, models, parameters, pair, direction,
    )

    def potential(trial):
        pair_trial = d4_two_body(positions, charges, cn, models, trial)
        _, atm = atm_three_body_energy_charge_derivative_dense(
            positions, charges, cn, models, trial, pair_trial,
        )
        return pair_trial.charge_derivative_hartree + atm

    step = 1.0e-5
    plus = replace(parameters, **{
        name: getattr(parameters, name) + step * value
        for name, value in direction.items()
    })
    minus = replace(parameters, **{
        name: getattr(parameters, name) - step * value
        for name, value in direction.items()
    })
    np.testing.assert_allclose(
        analytic, (potential(plus) - potential(minus)) / (2 * step),
        atol=1.0e-9, rtol=2.0e-6,
    )


def test_d4_global_second_parameter_direction_includes_atm():
    calculator = GFN2Calculator(["O", "H", "H"])
    positions = np.array([
        [0.0, 0.0, 0.0], [1.45, 0.0, 1.0], [-1.45, 0.0, 1.0],
    ])
    charges = np.array([-0.4, 0.2, 0.2])
    cn = np.array([1.8, 0.95, 0.95])
    models = calculator._d4_models
    parameters = calculator._d4_parameters
    prepared = prepare_d4_geometry(positions, cn, models, parameters)
    pair = d4_two_body(positions, charges, cn, models, parameters, prepared=prepared)
    direction = {"a1": 0.04, "a2": -0.03, "s8": 0.07, "s9": 0.09}
    analytic = d4_global_parameter_second_direction_dense(
        positions, pair, parameters, prepared, direction,
    )

    def partials(trial):
        geometry = prepare_d4_geometry(positions, cn, models, trial)
        result = d4_two_body(positions, charges, cn, models, trial, prepared=geometry)
        return d4_global_parameter_partials_dense(positions, result, trial, geometry)

    step = 1.0e-5
    plus = replace(parameters, **{
        name: getattr(parameters, name) + step * value
        for name, value in direction.items()
    })
    minus = replace(parameters, **{
        name: getattr(parameters, name) - step * value
        for name, value in direction.items()
    })
    upper, lower = partials(plus), partials(minus)
    for name in direction:
        np.testing.assert_allclose(
            analytic[name], (upper[name] - lower[name]) / (2 * step),
            atol=1.0e-9, rtol=2.0e-6,
        )


def test_d4_global_adjoint_parameter_charge_cross_response():
    calculator = GFN2Calculator(["O", "H", "H"])
    positions = np.array([
        [0.0, 0.0, 0.0], [1.45, 0.0, 1.0], [-1.45, 0.0, 1.0],
    ])
    charges = np.array([-0.4, 0.2, 0.2])
    charge_direction = np.array([0.03, -0.01, -0.02])
    cn = np.array([1.8, 0.95, 0.95])
    models = calculator._d4_models
    parameters = calculator._d4_parameters
    prepared = prepare_d4_geometry(positions, cn, models, parameters)
    pair = d4_two_body(positions, charges, cn, models, parameters, prepared=prepared)
    direction = {"a1": 0.04, "a2": -0.03, "s8": 0.07, "s9": 0.09}
    analytic = d4_global_head_adjoint_direction_dense(
        positions, charges, charge_direction, cn, models,
        parameters, pair, prepared, direction,
    )

    def partials(trial, trial_charges):
        geometry = prepare_d4_geometry(positions, cn, models, trial)
        result = d4_two_body(positions, trial_charges, cn, models, trial, prepared=geometry)
        return d4_global_parameter_partials_dense(positions, result, trial, geometry)

    step = 1.0e-5
    plus = replace(parameters, **{
        name: getattr(parameters, name) + step * value
        for name, value in direction.items()
    })
    minus = replace(parameters, **{
        name: getattr(parameters, name) - step * value
        for name, value in direction.items()
    })
    upper = partials(plus, charges + step * charge_direction)
    lower = partials(minus, charges - step * charge_direction)
    for name in direction:
        np.testing.assert_allclose(
            analytic[name], (upper[name] - lower[name]) / (2 * step),
            atol=1.0e-9, rtol=2.0e-6,
        )
from matrix_gfn2.multipole import AtomicMultipoles, anisotropic_energy_and_moment_potentials


def test_analytic_aes_head_adjoints_match_frozen_multipole_energy_differences():
    calculator = GFN2Calculator(["O", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, -0.12], [1.44, 0.0, 1.01], [-1.44, 0.0, 1.01],
    ])
    cn = np.array([1.8, 0.95, 0.95])
    multipoles = AtomicMultipoles(
        np.array([-0.4, 0.2, 0.2]),
        np.array([[0.1, 0.02, -0.04], [0.03, -0.01, 0.02], [-0.02, 0.01, 0.04]]),
        np.arange(27, dtype=float).reshape(3, 3, 3) * 0.001,
    )
    shifts = {
        "atom.dpol": np.zeros((3, 1)),
        "atom.qpol": np.zeros((3, 1)),
        "atom.mprad": np.zeros((3, 1)),
        "atom.mpvcn": np.zeros((3, 1)),
        **{f"global.{name}": np.zeros((1, 1)) for name in (
            "aesdmp3", "aesdmp5", "aesexp", "aesshift", "aesrmax",
        )},
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    analytic = analytic_aes_head_adjoints(positions, cn, state, multipoles)

    def energy(heads):
        trial = build_nn_parameter_state(numbers, calculator.parameters, heads)
        return anisotropic_energy_and_moment_potentials(
            multipoles, positions, trial.anisotropic_parameters(cn),
        )[0]

    step = 1.0e-5
    for name, values in shifts.items():
        for index in np.ndindex(values.shape):
            plus = {key: value.copy() for key, value in shifts.items()}
            minus = {key: value.copy() for key, value in shifts.items()}
            plus[name][index] += step
            minus[name][index] -= step
            reference = (energy(plus) - energy(minus)) / (2.0 * step)
            np.testing.assert_allclose(analytic[name][index], reference, atol=1.0e-9, rtol=2.0e-6)


def test_analytic_aes_parameter_potential_source_matches_difference():
    calculator = GFN2Calculator(["O", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, -0.12], [1.44, 0.0, 1.01], [-1.44, 0.0, 1.01],
    ])
    cn = np.array([1.8, 0.95, 0.95])
    multipoles = AtomicMultipoles(
        np.array([-0.4, 0.2, 0.2]),
        np.array([[0.1, 0.02, -0.04], [0.03, -0.01, 0.02], [-0.02, 0.01, 0.04]]),
        np.arange(27, dtype=float).reshape(3, 3, 3) * 0.001,
    )
    shifts = {
        **{name: np.zeros((3, 1)) for name in (
            "atom.dpol", "atom.qpol", "atom.mprad", "atom.mpvcn",
        )},
        **{f"global.{name}": np.zeros((1, 1)) for name in (
            "aesdmp3", "aesdmp5", "aesexp", "aesshift", "aesrmax",
        )},
    }
    direction = {
        "atom.dpol": np.array([[0.03], [-0.02], [0.01]]),
        "atom.qpol": np.array([[0.04], [0.02], [-0.03]]),
        "atom.mprad": np.array([[0.02], [-0.01], [0.03]]),
        "atom.mpvcn": np.array([[0.01], [0.02], [-0.01]]),
        "global.aesdmp3": np.array([[0.02]]),
        "global.aesdmp5": np.array([[-0.03]]),
        "global.aesexp": np.array([[0.04]]),
        "global.aesshift": np.array([[0.01]]),
        "global.aesrmax": np.array([[-0.02]]),
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    analytic = analytic_aes_parameter_moment_potential_direction(
        positions, cn, state, multipoles, direction,
    )

    def potentials(heads):
        trial = build_nn_parameter_state(numbers, calculator.parameters, heads)
        return anisotropic_energy_and_moment_potentials(
            multipoles, positions, trial.anisotropic_parameters(cn),
        )[1:]

    step = 1.0e-5
    plus = {name: shifts[name] + step * direction[name] for name in shifts}
    minus = {name: shifts[name] - step * direction[name] for name in shifts}
    for value, upper, lower in zip(analytic, potentials(plus), potentials(minus), strict=True):
        np.testing.assert_allclose(
            value, (upper - lower) / (2 * step), atol=1.0e-9, rtol=2.0e-6,
        )


def test_analytic_aes_second_parameter_and_moment_action():
    calculator = GFN2Calculator(["O", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, -0.12], [1.44, 0.0, 1.01], [-1.44, 0.0, 1.01],
    ])
    cn = np.array([1.8, 0.95, 0.95])
    multipoles = AtomicMultipoles(
        np.array([-0.4, 0.2, 0.2]),
        np.array([[0.1, 0.02, -0.04], [0.03, -0.01, 0.02], [-0.02, 0.01, 0.04]]),
        np.arange(27, dtype=float).reshape(3, 3, 3) * 0.001,
    )
    moment_direction = AtomicMultipoles(
        np.array([0.01, -0.02, 0.01]),
        np.arange(9, dtype=float).reshape(3, 3) * 0.002 - 0.005,
        np.arange(27, dtype=float).reshape(3, 3, 3) * 0.0002 - 0.002,
    )
    shifts = {
        **{name: np.zeros((3, 1)) for name in (
            "atom.dpol", "atom.qpol", "atom.mprad", "atom.mpvcn",
        )},
        **{f"global.{name}": np.zeros((1, 1)) for name in (
            "aesdmp3", "aesdmp5", "aesexp", "aesshift", "aesrmax",
        )},
    }
    direction = {
        "atom.dpol": np.array([[0.03], [-0.02], [0.01]]),
        "atom.qpol": np.array([[0.04], [0.02], [-0.03]]),
        "atom.mprad": np.array([[0.02], [-0.01], [0.03]]),
        "atom.mpvcn": np.array([[0.01], [0.02], [-0.01]]),
        "global.aesdmp3": np.array([[0.02]]),
        "global.aesdmp5": np.array([[-0.03]]),
        "global.aesexp": np.array([[0.04]]),
        "global.aesshift": np.array([[0.01]]),
        "global.aesrmax": np.array([[-0.02]]),
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    analytic = analytic_aes_head_adjoint_directional(
        positions, cn, state, multipoles, moment_direction, direction,
    )

    def adjoints(heads, moments):
        trial = build_nn_parameter_state(numbers, calculator.parameters, heads)
        return analytic_aes_head_adjoints(positions, cn, trial, moments)

    step = 1.0e-5
    plus = {name: shifts[name] + step * direction[name] for name in shifts}
    minus = {name: shifts[name] - step * direction[name] for name in shifts}
    moment_plus = AtomicMultipoles(
        multipoles.charges + step * moment_direction.charges,
        multipoles.dipoles_bohr + step * moment_direction.dipoles_bohr,
        multipoles.quadrupoles_bohr2 + step * moment_direction.quadrupoles_bohr2,
    )
    moment_minus = AtomicMultipoles(
        multipoles.charges - step * moment_direction.charges,
        multipoles.dipoles_bohr - step * moment_direction.dipoles_bohr,
        multipoles.quadrupoles_bohr2 - step * moment_direction.quadrupoles_bohr2,
    )
    upper, lower = adjoints(plus, moment_plus), adjoints(minus, moment_minus)
    for name in shifts:
        np.testing.assert_allclose(
            analytic[name], (upper[name] - lower[name]) / (2 * step),
            atol=2.0e-9, rtol=2.0e-6,
        )


def test_analytic_nn_head_adjoints_match_converged_scc_energy_differences():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN head-adjoint parity")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    _, adjoints, shifts = calculator._nn_parameter_response_state(positions)
    positions_bohr = positions / 0.529177210903
    indices = {
        "atom.gam": (0, 0), "atom.gam3": (0, 0),
        "atom.repa": (0, 0), "atom.repb": (0, 0),
        "atom.qpol": (0, 0), "atom.en": (0, 0),
        "atom.rcov": (0, 0), "atom.arad": (0, 0),
        "atom.mprad": (0, 0), "atom.mpvcn": (0, 0),
        "shell.lev": (0, 1), "shell.exp": (0, 1), "shell.kcn": (0, 1),
        "shell.poly": (0, 1), "shell.lpar": (0, 1),
        "shell.third": (0, 1),
        **{f"global.{name}": (0, 0) for name in (
            "ks", "kp", "kd", "ksd", "kpd", "enscale", "kexp",
            "aesdmp3", "aesdmp5", "aesexp", "aesshift", "aesrmax",
            "a1", "a2", "s8", "s9", "alphaj",
        )},
    }
    specs = {head.name: head for head in calculator.nn_overlay.info.heads}
    for name, index in indices.items():
        head = specs[name]
        raw_step = 1.0e-4 * float(head.denorm_scale)
        matrix_step = raw_step * _MATRIX_SHIFT_FACTORS.get(name, 1.0)
        plus = {key: value.copy() for key, value in shifts.items()}
        minus = {key: value.copy() for key, value in shifts.items()}
        plus[name][index] += matrix_step
        minus[name][index] -= matrix_step
        upper = calculator._nn_fixed_parameter_point(positions_bohr, plus, energy_only=True)
        lower = calculator._nn_fixed_parameter_point(positions_bohr, minus, energy_only=True)
        reference = (upper - lower) / (2.0 * raw_step)
        np.testing.assert_allclose(
            adjoints[name][index], reference, atol=3.0e-7, rtol=2.0e-4,
            err_msg=f"NN head {name}",
        )
    # Exercise both oxygen shells and hydrogen's one-shell normalization.
    exponent_head = specs["shell.exp"]
    raw_step = 1.0e-4 * float(exponent_head.denorm_scale)
    matrix_step = raw_step * _MATRIX_SHIFT_FACTORS.get("shell.exp", 1.0)
    for index in ((0, 0), (1, 0), (2, 0)):
        plus = {key: value.copy() for key, value in shifts.items()}
        minus = {key: value.copy() for key, value in shifts.items()}
        plus["shell.exp"][index] += matrix_step
        minus["shell.exp"][index] -= matrix_step
        upper = calculator._nn_fixed_parameter_point(positions_bohr, plus, energy_only=True)
        lower = calculator._nn_fixed_parameter_point(positions_bohr, minus, energy_only=True)
        reference = (upper - lower) / (2.0 * raw_step)
        np.testing.assert_allclose(
            adjoints["shell.exp"][index], reference,
            atol=3.0e-7, rtol=2.0e-4,
            err_msg=f"NN exponent head {index}",
        )


def test_analytic_repulsion_head_adjoints_match_energy_differences():
    calculator = GFN2Calculator(["C", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, 0.0], [2.1, 0.2, 0.0], [-1.5, 0.4, 0.1],
    ])
    shifts = {
        "atom.repa": np.array([[0.03], [0.02], [-0.01]]),
        "atom.repb": np.array([[0.01], [0.02], [-0.01]]),
        "global.kexp": np.array([[0.025]]),
    }

    def energy(heads):
        state = build_nn_parameter_state(numbers, calculator.parameters, heads)
        return repulsion_energy(
            numbers, positions, state.atoms, kexp=state.globals["kexp"],
        )

    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    analytic = analytic_repulsion_head_adjoints(numbers, positions, state)
    step = 1.0e-5
    for name, values in shifts.items():
        for index in np.ndindex(values.shape):
            plus = {key: value.copy() for key, value in shifts.items()}
            minus = {key: value.copy() for key, value in shifts.items()}
            plus[name][index] += step
            minus[name][index] -= step
            reference = (energy(plus) - energy(minus)) / (2.0 * step)
            np.testing.assert_allclose(
                analytic[name][index], reference, rtol=2.0e-7, atol=1.0e-10,
            )


def test_analytic_repulsion_mixed_and_parameter_curvature():
    calculator = GFN2Calculator(["C", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([[0.0, 0.1, 0.0], [2.1, 0.2, 0.0], [-1.5, 0.4, 0.1]])
    coordinate_direction = np.array([
        [0.2, -0.1, 0.3], [-0.2, 0.4, 0.1], [0.1, 0.2, -0.3],
    ])
    shifts = {
        "atom.repa": np.array([[0.03], [0.02], [-0.01]]),
        "atom.repb": np.array([[0.01], [0.02], [-0.01]]),
        "global.kexp": np.array([[0.025]]),
    }
    head_direction = {
        "atom.repa": np.array([[0.13], [-0.04], [0.08]]),
        "atom.repb": np.array([[0.02], [0.03], [-0.01]]),
        "global.kexp": np.array([[0.07]]),
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    analytic = analytic_repulsion_head_adjoint_directional(
        numbers, positions, state, coordinate_direction, head_direction,
    )
    step = 1.0e-5
    plus = {key: shifts[key] + step * head_direction[key] for key in shifts}
    minus = {key: shifts[key] - step * head_direction[key] for key in shifts}
    adjoint_plus = analytic_repulsion_head_adjoints(
        numbers, positions + step * coordinate_direction,
        build_nn_parameter_state(numbers, calculator.parameters, plus),
    )
    adjoint_minus = analytic_repulsion_head_adjoints(
        numbers, positions - step * coordinate_direction,
        build_nn_parameter_state(numbers, calculator.parameters, minus),
    )
    for name in shifts:
        np.testing.assert_allclose(
            analytic[name], (adjoint_plus[name] - adjoint_minus[name]) / (2 * step),
            rtol=2.0e-7, atol=2.0e-10,
        )
    # E_Rp and E_pR must be the same contraction (Maxwell reciprocity).
    plus_state = build_nn_parameter_state(numbers, calculator.parameters, plus)
    minus_state = build_nn_parameter_state(numbers, calculator.parameters, minus)
    gradient_direction = (
        repulsion_gradient(numbers, positions, plus_state.atoms,
                           kexp=plus_state.globals["kexp"])
        - repulsion_gradient(numbers, positions, minus_state.atoms,
                             kexp=minus_state.globals["kexp"])
    ) / (2 * step)
    mixed = analytic_repulsion_head_adjoint_directional(
        numbers, positions, state, coordinate_direction, {},
    )
    contraction = sum(float(np.sum(mixed[name] * head_direction[name])) for name in shifts)
    np.testing.assert_allclose(
        contraction, float(np.sum(gradient_direction * coordinate_direction)),
        rtol=2.0e-7, atol=2.0e-10,
    )


def test_nn_repulsion_chain_hessian_matches_gradient_difference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN repulsion Hessian")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    hessian = calculator.evaluate_nn_repulsion_chain_hessian(positions)
    assert np.max(np.abs(hessian - hessian.T)) < 1.0e-12

    def gradient(xyz_bohr):
        shifts = calculator.nn_overlay.matrix_parameter_shifts(
            calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
        )
        state = build_nn_parameter_state(
            calculator.atomic_numbers, calculator.parameters, shifts,
        )
        direct = repulsion_gradient(
            calculator.atomic_numbers, xyz_bohr, state.atoms,
            kexp=state.globals["kexp"],
        )
        adjoints = analytic_repulsion_head_adjoints(
            calculator.atomic_numbers, xyz_bohr, state,
        )
        raw_adjoints = {
            name: values * _MATRIX_SHIFT_FACTORS.get(name, 1.0)
            for name, values in adjoints.items()
        }
        response = calculator.nn_overlay.parameter_shift_vjp(
            calculator.atomic_numbers, xyz_bohr, raw_adjoints,
            charge=0.0, unpaired=0.0,
        )
        return direct + response

    xyz_bohr = positions / 0.529177210903
    step = 1.0e-4
    for column in (0, 2, 3, 6):
        direction = np.zeros_like(xyz_bohr)
        direction.reshape(-1)[column] = 1.0
        reference = (
            gradient(xyz_bohr + step * direction)
            - gradient(xyz_bohr - step * direction)
        ).reshape(-1) / (2 * step)
        np.testing.assert_allclose(
            hessian[:, column], reference, atol=5.0e-7, rtol=2.0e-5,
        )


def test_analytic_h0_head_adjoints_match_frozen_band_energy_differences():
    calculator = GFN2Calculator(["O", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, -0.12], [1.44, 0.0, 1.01], [-1.44, 0.0, 1.01],
    ])
    shifts = {
        "shell.lev": np.zeros((3, 4)),
        "shell.kcn": np.zeros((3, 4)),
        "shell.poly": np.zeros((3, 4)),
        "atom.arad": np.zeros((3, 1)),
        "atom.en": np.zeros((3, 1)),
        **{f"global.{name}": np.zeros((1, 1)) for name in (
            "ks", "kp", "kd", "ksd", "kpd", "enscale",
        )},
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    fixed = calculator._nn_fixed_parameter_point(
        positions, shifts, retain_orbitals=True,
    )
    assert fixed.orbital_state is not None
    overlap = fixed.orbital_state.overlap
    density = fixed.density
    basis = build_molecular_basis(
        numbers, positions, calculator.parameters, per_atom_elements=state.elements,
    )
    metadata = tuple(
        SimpleNamespace(
            atom_index=a, shell=label,
            slater_exponent=next(
                shell.slater_exponent for shell in state.elements[a].shells
                if shell.label == label
            ),
        )
        for a, label in zip(basis.spherical_atom, basis.spherical_shell, strict=True)
    )

    def h0_matrix(heads):
        trial = build_nn_parameter_state(numbers, calculator.parameters, heads)
        return extended_hueckel_hamiltonian(
            overlap, metadata, numbers, positions, trial.atoms, trial.orbitals,
            global_scalings=trial.globals,
        )

    analytic, fock = analytic_h0_head_adjoints(
        numbers, positions, state, overlap, density,
        fixed.orbital_state.ao_atom, fixed.orbital_state.ao_shell,
        return_fock_derivatives=True,
    )
    _, zero_density_fock = analytic_h0_head_adjoints(
        numbers, positions, state, overlap, np.zeros_like(density),
        fixed.orbital_state.ao_atom, fixed.orbital_state.ao_shell,
        return_fock_derivatives=True,
    )
    step = 1.0e-5
    for name, values in shifts.items():
        for index in np.ndindex(values.shape):
            plus = {key: value.copy() for key, value in shifts.items()}
            minus = {key: value.copy() for key, value in shifts.items()}
            plus[name][index] += step
            minus[name][index] -= step
            reference_fock = (h0_matrix(plus) - h0_matrix(minus)) / (2.0 * step)
            np.testing.assert_allclose(
                fock[name][index], reference_fock, rtol=2.0e-7, atol=1.0e-10,
            )
            np.testing.assert_allclose(
                zero_density_fock[name][index], reference_fock,
                rtol=2.0e-7, atol=1.0e-10,
            )
            reference = float(np.sum(density * reference_fock))
            np.testing.assert_allclose(
                analytic[name][index], reference, rtol=2.0e-7, atol=1.0e-10,
            )


def test_nn_h0_parameter_cpscf_matches_converged_density_difference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN parameter CPSCF")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    direction = np.zeros((3, 4))
    direction[0, 0] = 1.0
    analytic = calculator.evaluate_nn_h0_parameter_cpscf(
        positions, {"shell.lev": direction},
    )
    positions_bohr = positions / 0.529177210903
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, positions_bohr, charge=0.0, unpaired=0.0,
    )
    step = 1.0e-4
    plus = {key: value.copy() for key, value in shifts.items()}
    minus = {key: value.copy() for key, value in shifts.items()}
    plus["shell.lev"] += step * direction
    minus["shell.lev"] -= step * direction
    p_plus = calculator._nn_fixed_parameter_point(positions_bohr, plus).density
    p_minus = calculator._nn_fixed_parameter_point(positions_bohr, minus).density
    reference = (p_plus - p_minus) / (2.0 * step)
    assert analytic.residual_norm < 1.0e-8
    np.testing.assert_allclose(analytic.density_derivative, reference, atol=1.0e-5, rtol=1.0e-4)

    # For a level shift H0 is linear in the shifted parameter; the entire
    # level-level second derivative is this analytic CPSCF contraction.
    parameters = build_nn_parameter_state(calculator.atomic_numbers, calculator.parameters, shifts)
    fixed = calculator._nn_fixed_parameter_point(
        positions_bohr, shifts, retain_orbitals=True,
    )
    assert fixed.orbital_state is not None
    _, fock_sources = analytic_h0_head_adjoints(
        calculator.atomic_numbers, positions_bohr, parameters,
        fixed.orbital_state.overlap, fixed.density,
        fixed.orbital_state.ao_atom, fixed.orbital_state.ao_shell,
        return_fock_derivatives=True,
    )
    relaxed = analytic_h0_head_density_response_adjoints(
        fock_sources, analytic.density_derivative,
    )
    plus_adjoints = analytic_h0_head_adjoints(
        calculator.atomic_numbers, positions_bohr,
        build_nn_parameter_state(calculator.atomic_numbers, calculator.parameters, plus),
        fixed.orbital_state.overlap, p_plus,
        fixed.orbital_state.ao_atom, fixed.orbital_state.ao_shell,
    )
    minus_adjoints = analytic_h0_head_adjoints(
        calculator.atomic_numbers, positions_bohr,
        build_nn_parameter_state(calculator.atomic_numbers, calculator.parameters, minus),
        fixed.orbital_state.overlap, p_minus,
        fixed.orbital_state.ao_atom, fixed.orbital_state.ao_shell,
    )
    np.testing.assert_allclose(
        relaxed["shell.lev"],
        (plus_adjoints["shell.lev"] - minus_adjoints["shell.lev"]) / (2 * step),
        atol=1.0e-5, rtol=1.0e-4,
    )


def test_analytic_h0_second_parameter_cross_response():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN H0 second response")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    xyz_bohr = positions / 0.529177210903
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )
    level = np.zeros((3, 4))
    level[0, 0] = 0.05
    exponent = np.zeros((3, 4))
    exponent[0, 1] = 0.03
    direction = {
        "shell.lev": level, "shell.exp": exponent,
        "atom.arad": np.array([[0.02], [0.01], [-0.01]]),
        "atom.en": np.array([[0.03], [-0.01], [0.02]]),
        "global.ks": np.array([[0.04]]),
        "global.enscale": np.array([[0.02]]),
        "atom.gam": np.array([[0.01], [0.0], [-0.01]]),
    }
    response, ds = calculator.evaluate_nn_parameter_cpscf(
        positions, direction, return_overlap_direction=True,
    )
    fixed = calculator._nn_fixed_parameter_point(
        xyz_bohr, shifts, retain_orbitals=True,
    )
    assert fixed.orbital_state is not None
    state = build_nn_parameter_state(
        calculator.atomic_numbers, calculator.parameters, shifts,
    )
    h0_names = {"shell.lev", "shell.exp", "atom.arad", "atom.en",
                "global.ks", "global.enscale"}
    analytic = analytic_h0_head_adjoint_directional(
        calculator.atomic_numbers, xyz_bohr, state,
        fixed.orbital_state.overlap, ds,
        fixed.density, response.density_derivative,
        fixed.orbital_state.ao_atom, fixed.orbital_state.ao_shell,
        {name: value for name, value in direction.items() if name in h0_names},
    )

    def adjoints(heads):
        trial = calculator._nn_fixed_parameter_point(
            xyz_bohr, heads, retain_orbitals=True,
        )
        assert trial.orbital_state is not None
        parameters = build_nn_parameter_state(
            calculator.atomic_numbers, calculator.parameters, heads,
        )
        return analytic_h0_head_adjoints(
            calculator.atomic_numbers, xyz_bohr, parameters,
            trial.orbital_state.overlap, trial.density,
            trial.orbital_state.ao_atom, trial.orbital_state.ao_shell,
        )

    step = 1.0e-4
    plus = {name: value.copy() for name, value in shifts.items()}
    minus = {name: value.copy() for name, value in shifts.items()}
    for name, value in direction.items():
        plus[name] += step * value
        minus[name] -= step * value
    upper, lower = adjoints(plus), adjoints(minus)
    for name in analytic:
        np.testing.assert_allclose(
            analytic[name], (upper[name] - lower[name]) / (2 * step),
            atol=2.0e-6, rtol=2.0e-4,
        )


def test_analytic_h0_geometry_parameter_cross_response():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN H0 mixed response")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    xyz_bohr = positions / 0.529177210903
    direction = np.array([
        [0.03, -0.01, 0.02], [-0.02, 0.04, 0.01], [0.01, -0.03, -0.02],
    ])
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )
    fixed, worker = calculator._nn_fixed_parameter_point(
        xyz_bohr, shifts, retain_orbitals=True, return_worker=True,
    )
    assert fixed.orbital_state is not None
    response = worker.ground_state_coupled_response(fixed.orbital_state)
    matrices = worker.ground_state_derivative_matrices(fixed.orbital_state)
    state = build_nn_parameter_state(
        calculator.atomic_numbers, calculator.parameters, shifts,
    )
    analytic = analytic_h0_head_adjoint_directional(
        calculator.atomic_numbers, xyz_bohr, state,
        fixed.orbital_state.overlap,
        np.einsum("ab,abij->ij", direction, matrices.overlap_per_bohr),
        fixed.density,
        np.einsum("ab,abij->ij", direction, response.density_derivative),
        fixed.orbital_state.ao_atom, fixed.orbital_state.ao_shell,
        {}, coordinate_direction=direction,
    )

    def adjoints(xyz):
        trial = calculator._nn_fixed_parameter_point(
            xyz, shifts, retain_orbitals=True,
        )
        assert trial.orbital_state is not None
        return analytic_h0_head_adjoints(
            calculator.atomic_numbers, xyz, state,
            trial.orbital_state.overlap, trial.density,
            trial.orbital_state.ao_atom, trial.orbital_state.ao_shell,
        )

    step = 1.0e-3
    upper = adjoints(xyz_bohr + step * direction)
    lower = adjoints(xyz_bohr - step * direction)
    for name in analytic:
        np.testing.assert_allclose(
            analytic[name], (upper[name] - lower[name]) / (2 * step),
            atol=2.0e-5, rtol=2.0e-3,
        )


def test_analytic_exponent_second_parameter_cross_response():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN exponent second response")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    xyz_bohr = positions / 0.529177210903
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )
    level = np.zeros((3, 4))
    level[0, 0] = 0.05
    exponent = np.zeros((3, 4))
    exponent[0, 1] = 0.03
    direction = {
        "shell.lev": level, "shell.exp": exponent,
        "atom.gam": np.array([[0.01], [0.0], [-0.01]]),
        "global.aesdmp5": np.array([[0.03]]),
        "global.a2": np.array([[-0.02]]),
    }
    analytic = calculator.evaluate_nn_exponent_head_adjoint_response(positions, direction)
    original_overlay = calculator.nn_overlay

    class FrozenOverlay:
        info = original_overlay.info

        def __init__(self, values):
            self.values = values

        def matrix_parameter_shifts(self, *_args, **_kwargs):
            return self.values

    def adjoint(heads):
        with patch.object(calculator, "nn_overlay", FrozenOverlay(heads)):
            _, values, _ = calculator._nn_parameter_response_state(positions)
        return values["shell.exp"] / _MATRIX_SHIFT_FACTORS.get("shell.exp", 1.0)

    step = 1.0e-4
    plus = {name: value.copy() for name, value in shifts.items()}
    minus = {name: value.copy() for name, value in shifts.items()}
    for name, value in direction.items():
        plus[name] += step * value
        minus[name] -= step * value
    reference = (adjoint(plus) - adjoint(minus)) / (2 * step)
    np.testing.assert_allclose(analytic, reference, atol=3.0e-6, rtol=2.0e-4)


def test_analytic_exponent_geometry_parameter_cross_response():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN exponent geometry response")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    xyz_bohr = positions / 0.529177210903
    direction = np.array([
        [0.03, -0.01, 0.02], [-0.02, 0.04, 0.01], [0.01, -0.03, -0.02],
    ])
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )
    analytic = calculator.evaluate_nn_exponent_head_geometry_response(
        positions, direction,
    )
    original_overlay = calculator.nn_overlay

    class FrozenOverlay:
        info = original_overlay.info

        def matrix_parameter_shifts(self, *_args, **_kwargs):
            return shifts

    def adjoint(xyz):
        with patch.object(calculator, "nn_overlay", FrozenOverlay()):
            _, values, _ = calculator._nn_parameter_response_state(
                xyz * 0.529177210903,
            )
        return values["shell.exp"] / _MATRIX_SHIFT_FACTORS.get("shell.exp", 1.0)

    step = 1.0e-3
    reference = (
        adjoint(xyz_bohr + step * direction)
        - adjoint(xyz_bohr - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(analytic, reference, atol=3.0e-6, rtol=3.0e-4)
    translated = calculator.evaluate_nn_exponent_head_geometry_response(
        positions, np.tile([0.02, -0.03, 0.01], (3, 1)),
    )
    np.testing.assert_allclose(translated, 0.0, atol=1.0e-8)


def test_analytic_third_order_head_adjoints_match_frozen_energy_differences():
    calculator = GFN2Calculator(["O", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, -0.12], [1.44, 0.0, 1.01], [-1.44, 0.0, 1.01],
    ])
    shifts = {
        "atom.gam3": np.zeros((3, 1)),
        "shell.third": np.zeros((3, 4)),
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    fixed = calculator._nn_fixed_parameter_point(positions, shifts, retain_orbitals=True)
    assert fixed.orbital_state is not None
    basis = build_molecular_basis(
        numbers, positions, calculator.parameters, per_atom_elements=state.elements,
    )
    partition = _shell_partition(
        basis, numbers, calculator.parameters,
        per_atom_elements=state.elements, per_atom_third_scales=state.third_scales,
    )
    q = shell_charges(fixed.density, fixed.orbital_state.overlap, partition)
    labels = [None] * partition.nshells
    for orbital, index in enumerate(partition.orbital_shell):
        labels[index] = basis.spherical_shell[orbital]
    analytic = analytic_third_order_head_adjoints(
        numbers, state, q, partition.shell_atom, labels,
    )

    def energy(heads):
        trial = build_nn_parameter_state(numbers, calculator.parameters, heads)
        trial_partition = _shell_partition(
            basis, numbers, calculator.parameters,
            per_atom_elements=trial.elements,
            per_atom_third_scales=trial.third_scales,
        )
        return np.dot(np.asarray(trial_partition.third_order_hartree), q**3) / 3.0

    step = 1.0e-5
    for name, values in shifts.items():
        for index in np.ndindex(values.shape):
            plus = {key: value.copy() for key, value in shifts.items()}
            minus = {key: value.copy() for key, value in shifts.items()}
            plus[name][index] += step
            minus[name][index] -= step
            reference = (energy(plus) - energy(minus)) / (2.0 * step)
            np.testing.assert_allclose(analytic[name][index], reference, atol=1.0e-10, rtol=2.0e-7)


def test_analytic_scc_hardness_adjoints_match_frozen_energy_differences():
    calculator = GFN2Calculator(["O", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, -0.12], [1.44, 0.0, 1.01], [-1.44, 0.0, 1.01],
    ])
    shifts = {
        "atom.gam": np.zeros((3, 1)),
        "shell.lpar": np.zeros((3, 4)),
        "global.alphaj": np.zeros((1, 1)),
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    fixed = calculator._nn_fixed_parameter_point(positions, shifts, retain_orbitals=True)
    assert fixed.orbital_state is not None
    basis = build_molecular_basis(
        numbers, positions, calculator.parameters, per_atom_elements=state.elements,
    )
    partition = _shell_partition(basis, numbers, calculator.parameters, per_atom_elements=state.elements)
    q = shell_charges(fixed.density, fixed.orbital_state.overlap, partition)
    labels = [None] * partition.nshells
    for orbital, index in enumerate(partition.orbital_shell):
        labels[index] = basis.spherical_shell[orbital]
    analytic = analytic_scc_hardness_head_adjoints(
        numbers, positions, state, q, partition.shell_atom, labels,
    )

    def energy(heads):
        trial = build_nn_parameter_state(numbers, calculator.parameters, heads)
        trial_partition = _shell_partition(
            basis, numbers, calculator.parameters, per_atom_elements=trial.elements,
        )
        gamma = shell_interaction_matrix(
            positions, trial_partition, alphaj=trial.globals["alphaj"],
        )
        return 0.5 * q @ gamma @ q

    step = 1.0e-5
    for name, values in shifts.items():
        for index in np.ndindex(values.shape):
            plus = {key: value.copy() for key, value in shifts.items()}
            minus = {key: value.copy() for key, value in shifts.items()}
            plus[name][index] += step
            minus[name][index] -= step
            reference = (energy(plus) - energy(minus)) / (2.0 * step)
            np.testing.assert_allclose(analytic[name][index], reference, atol=1.0e-9, rtol=3.0e-6)


def test_analytic_scc_parameter_fock_source_matches_matrix_difference():
    calculator = GFN2Calculator(["O", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, -0.12], [1.44, 0.0, 1.01], [-1.44, 0.0, 1.01],
    ])
    shifts = {
        "atom.gam": np.zeros((3, 1)), "atom.gam3": np.zeros((3, 1)),
        "shell.lpar": np.zeros((3, 4)), "shell.third": np.zeros((3, 4)),
        "global.alphaj": np.zeros((1, 1)),
    }
    direction = {
        "atom.gam": np.array([[0.07], [-0.02], [0.04]]),
        "atom.gam3": np.array([[0.03], [0.01], [-0.02]]),
        "shell.lpar": np.array([[0.05, -0.02, 0.0, 0.0],
                                  [0.01, 0.0, 0.0, 0.0],
                                  [-0.03, 0.0, 0.0, 0.0]]),
        "shell.third": np.array([[0.02, -0.01, 0.0, 0.0],
                                   [0.03, 0.0, 0.0, 0.0],
                                   [-0.02, 0.0, 0.0, 0.0]]),
        "global.alphaj": np.array([[0.04]]),
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    fixed = calculator._nn_fixed_parameter_point(positions, shifts, retain_orbitals=True)
    assert fixed.orbital_state is not None
    basis = build_molecular_basis(
        numbers, positions, calculator.parameters, per_atom_elements=state.elements,
    )
    partition = _shell_partition(
        basis, numbers, calculator.parameters, per_atom_elements=state.elements,
        per_atom_third_scales=state.third_scales,
    )
    overlap = fixed.orbital_state.overlap
    q = shell_charges(fixed.density, overlap, partition)
    labels = [None] * partition.nshells
    for orbital, index in enumerate(partition.orbital_shell):
        labels[index] = basis.spherical_shell[orbital]
    source = analytic_scc_parameter_fock_direction(
        positions, state, q, partition.shell_atom, labels, overlap,
        partition.orbital_shell, direction,
    )

    def fock(heads):
        trial = build_nn_parameter_state(numbers, calculator.parameters, heads)
        trial_partition = _shell_partition(
            basis, numbers, calculator.parameters, per_atom_elements=trial.elements,
            per_atom_third_scales=trial.third_scales,
        )
        gamma = shell_interaction_matrix(
            positions, trial_partition, alphaj=trial.globals["alphaj"],
        )
        return monopole_fock(overlap, q, gamma, trial_partition)

    step = 1.0e-5
    plus = {name: shifts[name] + step * direction[name] for name in shifts}
    minus = {name: shifts[name] - step * direction[name] for name in shifts}
    np.testing.assert_allclose(
        source, (fock(plus) - fock(minus)) / (2 * step),
        atol=1.0e-9, rtol=2.0e-6,
    )


def test_analytic_scc_second_parameter_and_charge_action():
    calculator = GFN2Calculator(["O", "H", "H"])
    numbers = calculator.atomic_numbers
    positions = np.array([
        [0.0, 0.0, -0.12], [1.44, 0.0, 1.01], [-1.44, 0.0, 1.01],
    ])
    shifts = {
        "atom.gam": np.zeros((3, 1)), "atom.gam3": np.zeros((3, 1)),
        "shell.lpar": np.zeros((3, 4)), "shell.third": np.zeros((3, 4)),
        "global.alphaj": np.zeros((1, 1)),
    }
    direction = {
        "atom.gam": np.array([[0.07], [-0.02], [0.04]]),
        "atom.gam3": np.array([[0.03], [0.01], [-0.02]]),
        "shell.lpar": np.array([[0.05, -0.02, 0.0, 0.0],
                                  [0.01, 0.0, 0.0, 0.0],
                                  [-0.03, 0.0, 0.0, 0.0]]),
        "shell.third": np.array([[0.02, -0.01, 0.0, 0.0],
                                   [0.03, 0.0, 0.0, 0.0],
                                   [-0.02, 0.0, 0.0, 0.0]]),
        "global.alphaj": np.array([[0.04]]),
    }
    state = build_nn_parameter_state(numbers, calculator.parameters, shifts)
    basis = build_molecular_basis(
        numbers, positions, calculator.parameters, per_atom_elements=state.elements,
    )
    partition = _shell_partition(
        basis, numbers, calculator.parameters, per_atom_elements=state.elements,
        per_atom_third_scales=state.third_scales,
    )
    labels = [None] * partition.nshells
    for orbital, index in enumerate(partition.orbital_shell):
        labels[index] = basis.spherical_shell[orbital]
    q = np.linspace(-0.3, 0.2, partition.nshells)
    dq = np.linspace(0.02, -0.04, partition.nshells)
    analytic = analytic_scc_head_adjoint_directional(
        positions, state, q, dq, partition.shell_atom, labels, direction,
    )

    def adjoints(heads, charges):
        trial = build_nn_parameter_state(numbers, calculator.parameters, heads)
        return {
            **analytic_scc_hardness_head_adjoints(
                numbers, positions, trial, charges, partition.shell_atom, labels,
            ),
            **analytic_third_order_head_adjoints(
                numbers, trial, charges, partition.shell_atom, labels,
            ),
        }

    step = 1.0e-5
    plus = {name: shifts[name] + step * direction[name] for name in shifts}
    minus = {name: shifts[name] - step * direction[name] for name in shifts}
    upper, lower = adjoints(plus, q + step * dq), adjoints(minus, q - step * dq)
    for name in shifts:
        np.testing.assert_allclose(
            analytic[name], (upper[name] - lower[name]) / (2 * step),
            atol=1.0e-9, rtol=2.0e-6,
        )


def test_nn_scc_parameter_cpscf_matches_converged_density_difference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN SCC parameter CPSCF")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    direction = {
        "atom.gam": np.array([[0.08], [-0.02], [0.03]]),
        "atom.gam3": np.array([[0.02], [0.01], [-0.02]]),
        "global.alphaj": np.array([[0.03]]),
    }
    analytic = calculator.evaluate_nn_scc_parameter_cpscf(positions, direction)
    xyz_bohr = positions / 0.529177210903
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )
    step = 1.0e-4
    plus = {name: value.copy() for name, value in shifts.items()}
    minus = {name: value.copy() for name, value in shifts.items()}
    for name, values in direction.items():
        plus[name] += step * values
        minus[name] -= step * values
    p_plus = calculator._nn_fixed_parameter_point(xyz_bohr, plus).density
    p_minus = calculator._nn_fixed_parameter_point(xyz_bohr, minus).density
    reference = (p_plus - p_minus) / (2 * step)
    assert analytic.residual_norm < 1.0e-8
    np.testing.assert_allclose(
        analytic.density_derivative, reference, atol=1.0e-5, rtol=1.0e-4,
    )


def test_nn_aes_d4_parameter_cpscf_matches_converged_density_difference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN AES/D4 parameter CPSCF")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    direction = {
        "atom.qpol": np.array([[0.02], [-0.01], [0.01]]),
        "atom.mprad": np.array([[0.03], [0.0], [-0.02]]),
        "global.aesdmp3": np.array([[0.02]]),
        "global.a1": np.array([[0.03]]),
        "global.s9": np.array([[0.04]]),
    }
    analytic = calculator.evaluate_nn_aes_d4_parameter_cpscf(positions, direction)
    xyz_bohr = positions / 0.529177210903
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )
    step = 1.0e-4
    plus = {name: value.copy() for name, value in shifts.items()}
    minus = {name: value.copy() for name, value in shifts.items()}
    for name, values in direction.items():
        plus[name] += step * values
        minus[name] -= step * values
    p_plus = calculator._nn_fixed_parameter_point(xyz_bohr, plus).density
    p_minus = calculator._nn_fixed_parameter_point(xyz_bohr, minus).density
    reference = (p_plus - p_minus) / (2 * step)
    assert analytic.residual_norm < 1.0e-8
    np.testing.assert_allclose(
        analytic.density_derivative, reference, atol=1.0e-5, rtol=1.0e-4,
    )


def test_nn_exponent_parameter_cpscf_matches_converged_density_difference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN exponent CPSCF")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    direction = np.zeros((3, 4))
    direction[0, 1] = 0.07
    direction[1, 0] = -0.03
    analytic = calculator.evaluate_nn_exponent_parameter_cpscf(positions, direction)
    xyz_bohr = positions / 0.529177210903
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )
    step = 1.0e-4
    plus = {name: value.copy() for name, value in shifts.items()}
    minus = {name: value.copy() for name, value in shifts.items()}
    plus["shell.exp"] += step * direction
    minus["shell.exp"] -= step * direction
    p_plus = calculator._nn_fixed_parameter_point(xyz_bohr, plus).density
    p_minus = calculator._nn_fixed_parameter_point(xyz_bohr, minus).density
    reference = (p_plus - p_minus) / (2 * step)
    assert analytic.residual_norm < 1.0e-8
    np.testing.assert_allclose(
        analytic.density_derivative, reference, atol=1.0e-5, rtol=1.0e-4,
    )


def test_nn_cross_family_parameter_cpscf_matches_converged_density_difference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run cross-family NN CPSCF")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    exponent = np.zeros((3, 4))
    exponent[0, 1] = 0.03
    level = np.zeros((3, 4))
    level[0, 0] = 0.05
    direction = {
        "shell.lev": level, "atom.gam": np.array([[0.04], [0.0], [-0.02]]),
        "global.aesdmp5": np.array([[0.03]]),
        "global.a2": np.array([[-0.02]]), "shell.exp": exponent,
    }
    analytic = calculator.evaluate_nn_parameter_cpscf(positions, direction)
    xyz_bohr = positions / 0.529177210903
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )
    step = 1.0e-4
    plus = {name: value.copy() for name, value in shifts.items()}
    minus = {name: value.copy() for name, value in shifts.items()}
    for name, value in direction.items():
        plus[name] += step * value
        minus[name] -= step * value
    reference = (
        calculator._nn_fixed_parameter_point(xyz_bohr, plus).density
        - calculator._nn_fixed_parameter_point(xyz_bohr, minus).density
    ) / (2 * step)
    assert analytic.residual_norm < 1.0e-8
    np.testing.assert_allclose(
        analytic.density_derivative, reference, atol=1.0e-5, rtol=1.0e-4,
    )


def test_nn_scc_adjoint_cross_family_response_matches_converged_difference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run SCC cross-family response")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    xyz_bohr = positions / 0.529177210903
    exponent = np.zeros((3, 4))
    exponent[0, 1] = 0.03
    level = np.zeros((3, 4))
    level[0, 0] = 0.05
    direction = {
        "shell.lev": level, "atom.gam": np.array([[0.04], [0.0], [-0.02]]),
        "atom.gam3": np.array([[0.02], [0.0], [-0.01]]),
        "global.alphaj": np.array([[0.02]]),
        "global.aesdmp5": np.array([[0.03]]),
        "global.a2": np.array([[-0.02]]), "shell.exp": exponent,
    }
    analytic = calculator.evaluate_nn_scc_head_adjoint_response(positions, direction)
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )

    def scc_adjoints(heads):
        state = build_nn_parameter_state(
            calculator.atomic_numbers, calculator.parameters, heads,
        )
        fixed = calculator._nn_fixed_parameter_point(
            xyz_bohr, heads, retain_orbitals=True,
        )
        assert fixed.orbital_state is not None
        basis = build_molecular_basis(
            calculator.atomic_numbers, xyz_bohr, calculator.parameters,
            per_atom_elements=state.elements,
        )
        partition = _shell_partition(
            basis, calculator.atomic_numbers, calculator.parameters,
            per_atom_elements=state.elements,
            per_atom_third_scales=state.third_scales,
        )
        labels = [None] * partition.nshells
        for orbital, index in enumerate(partition.orbital_shell):
            labels[index] = basis.spherical_shell[orbital]
        q = shell_charges(fixed.density, fixed.orbital_state.overlap, partition)
        return {
            **analytic_scc_hardness_head_adjoints(
                calculator.atomic_numbers, xyz_bohr, state, q,
                partition.shell_atom, labels,
            ),
            **analytic_third_order_head_adjoints(
                calculator.atomic_numbers, state, q, partition.shell_atom, labels,
            ),
        }

    step = 1.0e-4
    plus = {name: value.copy() for name, value in shifts.items()}
    minus = {name: value.copy() for name, value in shifts.items()}
    for name, value in direction.items():
        plus[name] += step * value
        minus[name] -= step * value
    upper, lower = scc_adjoints(plus), scc_adjoints(minus)
    for name in analytic:
        np.testing.assert_allclose(
            analytic[name], (upper[name] - lower[name]) / (2 * step),
            atol=2.0e-6, rtol=2.0e-4,
        )


def test_nn_aes_d4_adjoint_cross_family_response_matches_converged_difference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run AES/D4 cross-family response")
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    xyz_bohr = positions / 0.529177210903
    exponent = np.zeros((3, 4))
    exponent[0, 1] = 0.03
    direction = {
        "atom.gam": np.array([[0.04], [0.0], [-0.02]]),
        "global.aesdmp5": np.array([[0.03]]),
        "global.a2": np.array([[-0.02]]), "shell.exp": exponent,
    }
    analytic = calculator.evaluate_nn_aes_d4_head_adjoint_response(positions, direction)
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, xyz_bohr, charge=0.0, unpaired=0.0,
    )

    def adjoints(heads):
        state = build_nn_parameter_state(
            calculator.atomic_numbers, calculator.parameters, heads,
        )
        fixed, worker = calculator._nn_fixed_parameter_point(
            xyz_bohr, heads, retain_orbitals=True, return_worker=True,
        )
        assert fixed.orbital_state is not None
        basis = build_molecular_basis(
            calculator.atomic_numbers, xyz_bohr, calculator.parameters,
            per_atom_elements=state.elements,
        )
        partition = _shell_partition(
            basis, calculator.atomic_numbers, calculator.parameters,
            per_atom_elements=state.elements,
            per_atom_third_scales=state.third_scales,
        )
        operators = prepare_pair_cumulative_multipole_operators(
            worker._post_scf_pair_integrals, xyz_bohr, basis.spherical_atom,
        )
        _, moments = dense_scc_observables(
            fixed.density, operators, partition.orbital_shell,
            partition.reference_population, worker._valence,
        )
        aes = analytic_aes_head_adjoints(
            xyz_bohr, worker._active_coordination, state, moments,
        )
        from matrix_gfn2.calculator import _d4_coordination, _covalent_radii
        cn = _d4_coordination(
            calculator.atomic_numbers, xyz_bohr, _covalent_radii(),
            worker._electronegativities,
        )
        geometry = prepare_d4_geometry(
            xyz_bohr, cn, worker._d4_models, worker._d4_parameters,
        )
        pair = d4_two_body(
            xyz_bohr, moments.charges, cn, worker._d4_models,
            worker._d4_parameters, prepared=geometry,
        )
        return {
            **aes,
            **{f"global.{name}": np.array([[value]])
               for name, value in d4_global_parameter_partials_dense(
                   xyz_bohr, pair, worker._d4_parameters, geometry,
               ).items()},
        }

    step = 1.0e-4
    plus = {name: value.copy() for name, value in shifts.items()}
    minus = {name: value.copy() for name, value in shifts.items()}
    for name, value in direction.items():
        plus[name] += step * value
        minus[name] -= step * value
    upper, lower = adjoints(plus), adjoints(minus)
    for name in analytic:
        np.testing.assert_allclose(
            analytic[name], (upper[name] - lower[name]) / (2 * step),
            atol=2.0e-6, rtol=2.0e-4,
        )


def test_nn_charge_dependent_atm_potential_matches_energy_difference():
    calculator = GFN2Calculator(["O", "H", "H"])
    positions = np.array([
        [0.0, 0.0, 0.0], [1.45, 0.0, 1.0], [-1.45, 0.0, 1.0],
    ])
    charges = np.array([-0.4, 0.2, 0.2])
    coordination = np.array([1.8, 0.95, 0.95])
    models = calculator._d4_models
    parameters = calculator._d4_parameters
    prepared = prepare_d4_geometry(positions, coordination, models, parameters)

    def evaluate(q):
        pair = d4_two_body(positions, q, coordination, models, parameters, prepared=prepared)
        return atm_three_body_energy_charge_derivative_dense(
            positions, q, coordination, models, parameters, pair,
        )

    energy, derivative = evaluate(charges)
    assert np.isfinite(energy)
    step = 1.0e-5
    for atom in range(3):
        displaced = np.zeros(3)
        displaced[atom] = step
        numerical = (evaluate(charges + displaced)[0] - evaluate(charges - displaced)[0]) / (2 * step)
        np.testing.assert_allclose(derivative[atom], numerical, atol=1e-11, rtol=1e-7)


def test_nn_charge_dependent_atm_hessian_matches_potential_difference():
    calculator = GFN2Calculator(["O", "H", "H"])
    positions = np.array([
        [0.0, 0.0, 0.0], [1.45, 0.0, 1.0], [-1.45, 0.0, 1.0],
    ])
    charges = np.array([-0.4, 0.2, 0.2])
    coordination = np.array([1.8, 0.95, 0.95])
    models = calculator._d4_models
    parameters = calculator._d4_parameters
    prepared = prepare_d4_geometry(positions, coordination, models, parameters)

    def potential(q):
        pair = d4_two_body(positions, q, coordination, models, parameters, prepared=prepared)
        return atm_three_body_energy_charge_derivative_dense(
            positions, q, coordination, models, parameters, pair,
        )[1]

    pair = d4_two_body(positions, charges, coordination, models, parameters, prepared=prepared)
    hessian = atm_three_body_charge_hessian_dense(
        positions, charges, coordination, models, parameters, pair,
    )
    step = 1.0e-5
    reference = np.empty_like(hessian)
    for atom in range(3):
        direction = np.eye(3)[atom] * step
        reference[:, atom] = (potential(charges + direction) - potential(charges - direction)) / (2.0 * step)
    np.testing.assert_allclose(hessian, reference, atol=1.0e-9, rtol=2.0e-6)


@pytest.mark.parametrize(
    ("path", "reference"),
    [
        ("validation/references/h2o.xyz", -4.8381177597326381),
        ("data/lcb26/geometries/PCS2/ethane.xyz", -6.9994205781780527),
    ],
)
def test_native_nn_development_energy_matches_provisional_reference(path, reference):
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run end-to-end energy parity")
    root = Path(__file__).resolve().parents[1]
    lines = (root / path).read_text().splitlines()[2:]
    symbols = [line.split()[0] for line in lines]
    positions = np.array([[float(value) for value in line.split()[1:4]] for line in lines])
    calculator = GFN2Calculator(symbols)
    energy = calculator.evaluate_nn_energy_development(positions, model_name)
    np.testing.assert_allclose(energy, reference, atol=1e-9, rtol=0)


def test_native_nn_development_water_gradient_matches_provisional_reference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run end-to-end derivative parity")
    root = Path(__file__).resolve().parents[1]
    lines = (root / "validation/references/h2o.xyz").read_text().splitlines()[2:]
    positions = np.array([[float(value) for value in line.split()[1:4]] for line in lines])
    reference = json.loads((root / "tests/fixtures/nn_xtb_water_energy_gradient.json").read_text())
    calculator = GFN2Calculator([line.split()[0] for line in lines])
    energy, gradient = calculator.evaluate_nn_derivatives_development(
        positions, model_name, order=1, step_bohr=1.0e-4,
    )
    np.testing.assert_allclose(energy, reference["energy_hartree"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        gradient, reference["gradient_hartree_per_bohr"], atol=1e-7, rtol=0,
    )


def test_native_nn_development_water_hessian_matches_provisional_reference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run end-to-end Hessian parity")
    root = Path(__file__).resolve().parents[1]
    lines = (root / "validation/references/h2o.xyz").read_text().splitlines()[2:]
    positions = np.array([[float(value) for value in line.split()[1:4]] for line in lines])
    calculator = GFN2Calculator([line.split()[0] for line in lines])
    _, _, hessian = calculator.evaluate_nn_derivatives_development(
        positions, model_name, order=2, step_bohr=1.0e-3,
    )
    entries = np.loadtxt(root / "tests/fixtures/nn_xtb_water_hessian.tsv", skiprows=1)
    reference = np.zeros((9, 9))
    for row, column, value in entries:
        reference[int(row), int(column)] = value
    np.testing.assert_allclose(hessian, reference, atol=1e-6, rtol=0)


def test_public_nn_calculator_energy_gradient_properties_and_hessian():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run public NN calculator parity")
    root = Path(__file__).resolve().parents[1]
    lines = (root / "validation/references/h2o.xyz").read_text().splitlines()[2:]
    symbols = [line.split()[0] for line in lines]
    positions = np.array([[float(value) for value in line.split()[1:4]] for line in lines])
    reference = json.loads((root / "tests/fixtures/nn_xtb_water_energy_gradient.json").read_text())
    calculator = GFN2Calculator(symbols, nn_enabled=True, nn_model_path=model_name)
    result = calculator.evaluate(positions)
    assert result.converged
    np.testing.assert_allclose(result.energy_hartree, reference["energy_hartree"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr,
        reference["gradient_hartree_per_bohr"], atol=1e-7, rtol=0,
    )
    audit = calculator.evaluate(positions, gradient_step_bohr=1.0e-4)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr,
        audit.gradient_hartree_per_bohr, atol=1e-7, rtol=0,
    )
    assert result.charges_electron.shape == (3,)
    assert abs(np.sum(result.charges_electron)) < 1e-10
    assert result.bond_orders.shape == (3, 3)
    np.testing.assert_allclose(
        calculator.evaluate_energy(positions), result.energy_hartree,
        atol=1e-9, rtol=0,
    )
    hessian = numerical_hessian(calculator, positions)
    assert hessian.shape == (9, 9)
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-12, rtol=0)
    harmonic = harmonic_analysis(hessian, positions, np.array([15.999, 1.008, 1.008]))
    np.testing.assert_allclose(
        harmonic.frequencies_cm1,
        reference["frequencies_cm_inverse"], atol=0.03, rtol=0,
    )


def test_public_nn_optimizer_uses_nn_surface():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run NN optimizer")
    root = Path(__file__).resolve().parents[1]
    lines = (root / "validation/references/h2o.xyz").read_text().splitlines()[2:]
    symbols = [line.split()[0] for line in lines]
    positions = np.array([[float(value) for value in line.split()[1:4]] for line in lines])
    positions[1, 0] += 0.04
    calculator = GFN2Calculator(symbols, nn_enabled=True, nn_model_path=model_name)
    result = optimize_geometry(calculator, positions, maximum_iterations=2)
    assert result.iterations >= 1
    assert result.energy_hartree < result.trajectory[0].energy_hartree


def test_nn_mixed_response_hessian_assembles_all_chain_rule_blocks():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run mixed-response Hessian parity")
    root = Path(__file__).resolve().parents[1]
    lines = (root / "validation/references/h2o.xyz").read_text().splitlines()[2:]
    symbols = [line.split()[0] for line in lines]
    positions = np.array([[float(value) for value in line.split()[1:4]] for line in lines])
    calculator = GFN2Calculator(symbols, nn_enabled=True, nn_model_path=model_name)
    result = calculator.evaluate_nn_hessian_mixed_response(positions)
    blocks = (
        result.fixed_parameter_hartree_per_bohr2,
        result.parameter_geometry_hartree_per_bohr2,
        result.head_adjoint_response_hartree_per_bohr2,
        result.network_curvature_hartree_per_bohr2,
    )
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2, sum(blocks), atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        result.hessian_hartree_per_bohr2,
        result.hessian_hartree_per_bohr2.T, atol=1e-14, rtol=0,
    )
    assert result.chain_rule_error_hartree_per_bohr2 < 2e-7
    assert result.reciprocity_error_hartree_per_bohr2 < 2e-6
    assert np.max(np.abs(blocks[1] + blocks[2])) > 1e-5
    entries = np.loadtxt(root / "tests/fixtures/nn_xtb_water_hessian.tsv", skiprows=1)
    reference = np.zeros((9, 9))
    for row, column, value in entries:
        reference[int(row), int(column)] = value
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2, reference, atol=3e-6, rtol=0)


def test_nn_fixed_parameter_analytic_hessian_matches_frozen_gradient_directions():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run frozen-NN Hessian parity")
    positions = np.array([
        [0.0, 0.0, -0.063], [0.762, 0.0, 0.535], [-0.762, 0.0, 0.535],
    ])
    calculator = GFN2Calculator(
        ["O", "H", "H"], nn_enabled=True, nn_model_path=model_name,
    )
    reference_bohr = positions / 0.529177210903
    shifts = calculator.nn_overlay.matrix_parameter_shifts(
        calculator.atomic_numbers, reference_bohr, charge=0.0, unpaired=0.0,
    )
    analytic = calculator.evaluate_nn_fixed_parameter_hessian(positions)
    step = 1.0e-4
    for column in (0, 2, 4, 6, 8):
        direction = np.zeros_like(reference_bohr)
        direction.reshape(-1)[column] = 1.0
        upper = calculator._nn_fixed_parameter_point(
            reference_bohr + step * direction, shifts,
        ).gradient_hartree_per_bohr
        lower = calculator._nn_fixed_parameter_point(
            reference_bohr - step * direction, shifts,
        ).gradient_hartree_per_bohr
        np.testing.assert_allclose(
            analytic.hessian_hartree_per_bohr2[:, column],
            ((upper - lower) / (2.0 * step)).reshape(-1),
            atol=5.0e-6, rtol=0.0,
        )


def test_public_nn_tiopronin_energy_and_gradient_match_provisional_reference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run tiopronin NN parity")
    root = Path(__file__).resolve().parents[1]
    lines = (root / "tests/fixtures/nn_xtb_tiopronin.xyz").read_text().splitlines()[2:]
    symbols = [line.split()[0] for line in lines]
    positions = np.array([[float(value) for value in line.split()[1:4]] for line in lines])
    result = GFN2Calculator(
        symbols, nn_enabled=True, nn_model_path=model_name,
    ).evaluate(positions)
    reference_gradient = np.array([
        [0.0010814128733335, -0.0000736755239370, -0.0079407736448123],
        [0.0038528193578183, -0.0225214947379417, 0.0067270183289865],
        [-0.0084785602435560, 0.0264870278611751, -0.0028155839122970],
        [-0.0462181830071092, -0.0013177268720736, 0.0270851931251056],
        [0.0012424170787884, -0.0063498505366707, -0.0157992813634873],
        [0.0479528913629911, 0.0099059469978120, -0.0193017061281507],
        [-0.0045886161464003, 0.0140780139021756, -0.0124315381982941],
        [-0.0367540013650415, -0.0454578659906980, -0.0198683657183353],
        [-0.0003153739939243, 0.0222066789398004, -0.0050107973310647],
        [0.0146404831789357, 0.0050239011720327, 0.0082048964796021],
        [-0.0009855117301085, -0.0023448530513977, 0.0011278442839345],
        [0.0022923149375264, -0.0014490614617924, 0.0011068797556240],
        [-0.0005341678738080, 0.0006131482884925, -0.0019760900423134],
        [0.0008640441732683, 0.0044920419711895, 0.0019642434859790],
        [0.0030476276108524, -0.0172091897644186, -0.0133884973820674],
        [0.0003442725517978, 0.0131184485410842, 0.0254023479241709],
        [-0.0016916748362616, 0.0041285174343351, 0.0021915070154107],
        [-0.0027735556621149, -0.0026268042338456, 0.0029399778209592],
        [0.0270213617330125, -0.0007032029353214, 0.0217827255010496],
    ])
    np.testing.assert_allclose(result.energy_hartree, -32.4341051126132669, atol=1e-9, rtol=0)
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, reference_gradient, atol=1e-7, rtol=0)


def test_nn_request_without_model_fails_closed():
    with pytest.raises(ValueError, match="requires nn_model_path"):
        GFN2Calculator(["O", "H", "H"], nn_enabled=True)


def test_repeated_head_declarations_are_preserved(tmp_path):
    header = (
        b"arch = mace\n"
        b"head = atom.gam atomwise 1 5.00000000000000000e-1\n"
        b"head = shell.lev atomwise 4 2.00000000000000000e0\n"
        b"head = global.ks global 1 1.85000000000000009e0\n"
    )
    contents = b"GFN2NN\0" + struct.pack("<IQ", 1, len(header)) + header
    contents += struct.pack("<Q", 0)
    checksum = 0xCBF29CE484222325
    for byte in contents:
        checksum = ((checksum ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    model = tmp_path / "multiple-heads.gfn2nn"
    model.write_bytes(contents + struct.pack("<Q", checksum))
    info = read_gfn2nn_header(model)
    assert [head.name for head in info.heads] == [
        "atom.gam", "shell.lev", "global.ks",
    ]
    assert [head.output_count for head in info.heads] == [1, 4, 1]
    assert [head.denorm_scale for head in info.heads] == [0.5, 2.0, 1.85]


def test_raw_reference_to_matrix_parameter_unit_factors():
    assert _MATRIX_SHIFT_FACTORS["atom.gam3"] == 0.1
    assert _MATRIX_SHIFT_FACTORS["atom.qpol"] == 0.01
    assert _MATRIX_SHIFT_FACTORS["shell.lev"] == 1.0 / EV_PER_HARTREE
    assert _MATRIX_SHIFT_FACTORS["shell.kcn"] == 0.1 / EV_PER_HARTREE
    assert _MATRIX_SHIFT_FACTORS["shell.poly"] == 0.01
    assert _MATRIX_SHIFT_FACTORS["shell.lpar"] == 0.1
    assert _MATRIX_SHIFT_FACTORS["global.enscale"] == 0.01


def test_parameter_state_applies_per_atom_shell_and_global_shifts():
    parameters = load_gfn2_parameters()
    hydrogen = parameters.elements[1]
    shifts = {
        "atom.gam": np.array([[0.02], [-0.03]]),
        "atom.arad": np.array([[0.1], [-0.05]]),
        "shell.lev": np.array([[0.01, 0.0, 0.0, 0.0],
                                [-0.02, 0.0, 0.0, 0.0]]),
        "shell.third": np.array([[0.1, 0.0, 0.0, 0.0],
                                  [-0.2, 0.0, 0.0, 0.0]]),
        "global.enscale": np.array([[0.001]]),
    }
    state = build_nn_parameter_state((1, 1), parameters, shifts)
    assert state.floor_events == ()
    np.testing.assert_allclose(
        [element.hubbard_hartree for element in state.elements],
        [hydrogen.hubbard_hartree + 0.02, hydrogen.hubbard_hartree - 0.03],
    )
    np.testing.assert_allclose(
        [value["1s"].level_hartree for value in state.orbitals],
        [hydrogen.shells[0].level_hartree + 0.01,
         hydrogen.shells[0].level_hartree - 0.02],
    )
    np.testing.assert_allclose([item["1s"] for item in state.third_scales], [1.1, 0.8])
    assert state.globals["enscale"] == 0.021
    baseline = build_nn_parameter_state((1, 1), parameters, {})
    assert baseline.elements == (hydrogen, hydrogen)
    np.testing.assert_allclose(
        [item.d4_covalent_radius_bohr for item in state.atoms],
        [baseline.atoms[0].d4_covalent_radius_bohr + 0.2,
         baseline.atoms[1].d4_covalent_radius_bohr - 0.1],
    )


def test_parameter_state_preserves_absent_shell_couplings():
    parameters = load_gfn2_parameters()
    helium = parameters.elements[2]
    assert helium.shells[1].coordination_shift_hartree == 0.0
    state = build_nn_parameter_state(
        (2,), parameters,
        {"shell.kcn": np.full((1, 4), 0.3),
         "shell.lpar": np.full((1, 4), 0.2)},
    )
    assert state.elements[0].shells[1].coordination_shift_hartree == 0.0
    assert state.elements[0].shells[0].hubbard_scale == helium.shells[0].hubbard_scale


def test_parameter_state_builds_shifted_aes_and_d4_consumers():
    parameters = load_gfn2_parameters()
    state = build_nn_parameter_state(
        (8, 1), parameters,
        {"atom.mprad": np.array([[0.1], [-0.05]]),
         "atom.mpvcn": np.array([[0.2], [-0.1]]),
         "global.aesexp": np.array([[0.1]]),
         "global.aesshift": np.array([[0.05]]),
         "global.aesrmax": np.array([[0.2]]),
         "global.aesdmp3": np.array([[0.1]]),
         "global.aesdmp5": np.array([[-0.1]]),
         "global.a1": np.array([[0.01]]),
         "global.a2": np.array([[-0.02]]),
         "global.s8": np.array([[0.03]]),
         "global.s9": np.array([[-0.04]])},
    )
    d4 = state.d4_parameters(D4Parameters((1.0,)))
    assert (d4.a1, d4.a2, d4.s8, d4.s9) == (0.53, 4.98, 2.73, 4.96)
    cn = np.array([1.3, 0.5])
    aes = state.anisotropic_parameters(cn)
    base = np.array([element.multipole_radius_bohr for element in state.elements])
    vcn = np.array([
        element.multipole_valence_coordination for element in state.elements
    ])
    expected = base + (state.globals["aesrmax"] - base) / (
        1.0 + np.exp(-state.globals["aesexp"] * (
            cn - vcn - state.globals["aesshift"]
        ))
    )
    np.testing.assert_allclose(aes.damping_radius_bohr, expected)
    assert aes.a3 == state.globals["aesdmp3"]
    assert aes.a5 == state.globals["aesdmp5"]


def test_basis_and_shell_partition_accept_distinct_parameters_for_same_element():
    parameters = load_gfn2_parameters()
    hydrogen = parameters.elements[1]
    shifted_shell = replace(
        hydrogen.shells[0], slater_exponent=hydrogen.shells[0].slater_exponent + 0.1,
    )
    shifted = replace(
        hydrogen, hubbard_hartree=hydrogen.hubbard_hartree + 0.05,
        shells=(shifted_shell,),
    )
    basis = build_molecular_basis(
        (1, 1), np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]), parameters,
        per_atom_elements=(hydrogen, shifted),
    )
    assert basis.cartesian_orbitals[0].slater_exponent == hydrogen.shells[0].slater_exponent
    assert basis.cartesian_orbitals[1].slater_exponent == shifted_shell.slater_exponent
    partition = _shell_partition(
        basis, (1, 1), parameters, per_atom_elements=(hydrogen, shifted),
    )
    assert partition.hardness_hartree[0] == hydrogen.hubbard_hartree * hydrogen.shells[0].hubbard_scale
    assert partition.hardness_hartree[1] == shifted.hubbard_hartree * shifted_shell.hubbard_scale


def test_hamiltonian_and_pair_derivatives_keep_per_atom_parameters():
    parameters = load_gfn2_parameters()
    xyz = np.array([[0.0, 0.0, 0.0], [1.4, 0.1, 0.0]])
    basis = build_molecular_basis((1, 1), xyz, parameters)
    orbitals = basis.cartesian_orbitals
    baseline = AtomParameters(1.3, 1.0, 0.7, 0.8, 2.2)
    different = replace(baseline, alpha=1.8, covalent_radius_bohr=0.9)
    shell = OrbitalParameters(-0.5, 0.01, 0.2)
    other_shell = replace(shell, level_hartree=-0.4)
    by_atom = (baseline, different)
    orbital_by_atom = ({"1s": shell}, {"1s": other_shell})
    h0 = extended_hueckel_hamiltonian(
        np.eye(2), orbitals, (1, 1), xyz, by_atom, orbital_by_atom,
    )
    cn = coordination_numbers((1, 1), xyz, by_atom)
    np.testing.assert_allclose(np.diag(h0),
                               [-0.5 - 0.01 * cn[0], -0.4 - 0.01 * cn[1]])
    assert not np.isclose(h0[0, 0], h0[1, 1])
    legacy = repulsion_energy((1, 1), xyz, {1: baseline})
    energy = repulsion_energy((1, 1), xyz, by_atom)
    assert energy != legacy
    np.testing.assert_allclose(
        repulsion_energy_sparse((1, 1), xyz, by_atom), energy,
    )
    analytic = repulsion_gradient((1, 1), xyz, by_atom)
    np.testing.assert_allclose(
        repulsion_gradient_sparse((1, 1), xyz, by_atom), analytic,
    )
    step = 1e-5
    plus = xyz.copy()
    minus = xyz.copy()
    plus[0, 0] += step
    minus[0, 0] -= step
    fd = (repulsion_energy((1, 1), plus, by_atom)
          - repulsion_energy((1, 1), minus, by_atom)) / (2 * step)
    np.testing.assert_allclose(analytic[0, 0], fd, atol=1e-9)
    jacobian = coordination_number_jacobian((1, 1), xyz, by_atom)
    fd_cn = (coordination_numbers((1, 1), plus, by_atom)
             - coordination_numbers((1, 1), minus, by_atom)) / (2 * step)
    np.testing.assert_allclose(jacobian[:, 0, 0], fd_cn, atol=1e-9)
    h0_derivative = extended_hueckel_hamiltonian_derivative(
        np.eye(2), np.zeros((2, 3, 2, 2)), orbitals, (1, 1), xyz,
        by_atom, orbital_by_atom, jacobian,
    )
    h0_plus = extended_hueckel_hamiltonian(
        np.eye(2), orbitals, (1, 1), plus, by_atom, orbital_by_atom,
    )
    h0_minus = extended_hueckel_hamiltonian(
        np.eye(2), orbitals, (1, 1), minus, by_atom, orbital_by_atom,
    )
    np.testing.assert_allclose(
        h0_derivative[0, 0], (h0_plus - h0_minus) / (2 * step), atol=1e-9,
    )
    direction = np.array([[0.1, 0.2, 0.3], [-0.3, 0.1, 0.2]])
    hvp = repulsion_hessian_vector_product_sparse(
        (1, 1), xyz, direction, by_atom,
    )
    fd_hvp = (repulsion_gradient((1, 1), xyz + step * direction, by_atom)
              - repulsion_gradient((1, 1), xyz - step * direction, by_atom)) / (2 * step)
    np.testing.assert_allclose(hvp, fd_hvp, atol=1e-9)


def test_h0_global_heads_change_offdiagonal_and_keep_fixed_parameter_derivative():
    parameters = load_gfn2_parameters()
    xyz = np.array([[0.0, 0.0, 0.0], [1.4, 0.1, 0.0]])
    orbitals = build_molecular_basis((1, 1), xyz, parameters).cartesian_orbitals
    atom = AtomParameters(1.3, 1.0, 0.7, 0.8, 2.2)
    by_atom = (atom, replace(atom, electronegativity=3.1))
    orbital_by_atom = ({"1s": OrbitalParameters(-0.5, 0.01, 0.2)},) * 2
    overlap = np.array([[1.0, 0.2], [0.2, 1.0]])
    globals = build_nn_parameter_state((1, 1), parameters, {}).globals
    baseline = extended_hueckel_hamiltonian(
        overlap, orbitals, (1, 1), xyz, by_atom, orbital_by_atom,
        global_scalings=globals,
    )
    shifted = {**globals, "ks": globals["ks"] + 0.1,
               "enscale": globals["enscale"] + 0.01}
    changed = extended_hueckel_hamiltonian(
        overlap, orbitals, (1, 1), xyz, by_atom, orbital_by_atom,
        global_scalings=shifted,
    )
    assert changed[0, 1] != baseline[0, 1]
    assert changed[0, 0] == baseline[0, 0]
    step = 1e-5
    plus = xyz.copy()
    minus = xyz.copy()
    plus[0, 0] += step
    minus[0, 0] -= step
    jacobian = coordination_number_jacobian((1, 1), xyz, by_atom)
    analytic = extended_hueckel_hamiltonian_derivative(
        overlap, np.zeros((2, 3, 2, 2)), orbitals, (1, 1), xyz,
        by_atom, orbital_by_atom, jacobian, global_scalings=shifted,
    )
    fplus = extended_hueckel_hamiltonian(
        overlap, orbitals, (1, 1), plus, by_atom, orbital_by_atom,
        global_scalings=shifted,
    )
    fminus = extended_hueckel_hamiltonian(
        overlap, orbitals, (1, 1), minus, by_atom, orbital_by_atom,
        global_scalings=shifted,
    )
    np.testing.assert_allclose(analytic[0, 0], (fplus - fminus) / (2 * step), atol=1e-9)


def test_repulsion_global_exponent_energy_gradient_hessian_consistency():
    xyz = np.array([[0.0, 0.0, 0.0], [2.5, 0.2, 0.1]])
    atoms = (AtomParameters(1.3, 4.0, 1.2, 1.5, 2.5),
             AtomParameters(1.5, 4.2, 1.1, 1.4, 2.4))
    kexp = 1.43
    energy = repulsion_energy((6, 6), xyz, atoms, kexp=kexp)
    assert energy != repulsion_energy((6, 6), xyz, atoms)
    np.testing.assert_allclose(
        repulsion_energy_sparse((6, 6), xyz, atoms, kexp=kexp), energy,
    )
    grad = repulsion_gradient((6, 6), xyz, atoms, kexp=kexp)
    np.testing.assert_allclose(
        repulsion_gradient_sparse((6, 6), xyz, atoms, kexp=kexp), grad,
    )
    step = 1e-5
    direction = np.array([[0.2, 0.1, -0.3], [0.0, -0.2, 0.1]])
    fd = (repulsion_gradient((6, 6), xyz + step * direction, atoms, kexp=kexp)
          - repulsion_gradient((6, 6), xyz - step * direction, atoms, kexp=kexp)) / (2 * step)
    hvp = repulsion_hessian_vector_product_sparse(
        (6, 6), xyz, direction, atoms, kexp=kexp,
    )
    np.testing.assert_allclose(hvp, fd, atol=1e-9)


def test_scc_global_alphaj_energy_gradient_hessian_consistency():
    xyz = np.array([[0.0, 0.0, 0.0], [1.6, 0.2, -0.1]])
    direction = np.array([[0.2, -0.1, 0.1], [-0.1, 0.2, 0.1]])
    partition = ShellPartition((0, 1), (0, 1), (1.0, 1.0),
                               (0.5, 0.7), (0.0, 0.0))
    charges = np.array([0.2, -0.2])
    alphaj = 1.93
    interaction = shell_interaction_matrix(xyz, partition, alphaj=alphaj)
    assert interaction[0, 1] != shell_interaction_matrix(xyz, partition)[0, 1]
    grad = frozen_charge_scc_gradient(xyz, charges, partition, alphaj=alphaj)
    step = 1e-5
    plus = xyz.copy()
    minus = xyz.copy()
    plus[0, 0] += step
    minus[0, 0] -= step
    energy = lambda positions: monopole_energy(
        charges, shell_interaction_matrix(positions, partition, alphaj=alphaj),
        partition,
    )
    np.testing.assert_allclose(
        grad[0, 0], (energy(plus) - energy(minus)) / (2 * step), atol=1e-10,
    )
    hvp = frozen_charge_scc_hessian_vector_product(
        xyz, direction, charges, partition, alphaj=alphaj,
    )
    fd = (frozen_charge_scc_gradient(
        xyz + step * direction, charges, partition, alphaj=alphaj,
    ) - frozen_charge_scc_gradient(
        xyz - step * direction, charges, partition, alphaj=alphaj,
    )) / (2 * step)
    np.testing.assert_allclose(hvp, fd, atol=1e-10)


def test_water_descriptors_and_heads_match_rust_reference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run the reference parity gate")
    model = Path(model_name)
    assert sha256(model.read_bytes()).hexdigest() == (
        "ccd73e3e18c28559ba816dba59ea63d1fae5bb4c5ccc330de459ad7b64a4c339"
    )
    overlay = NNXTBOverlay(model)
    positions = np.array([
        [0.0, 0.0, 0.0], [1.4, 0.1, 0.25], [-0.35, 1.36, 0.2],
    ])
    descriptors = overlay.forward_descriptors([8, 1, 1], positions)
    heads = overlay.forward_head_outputs([8, 1, 1], positions)
    raw_shifts = overlay.parameter_shifts([8, 1, 1], positions)
    matrix_shifts = overlay.matrix_parameter_shifts([8, 1, 1], positions)
    for name, value in raw_shifts.items():
        np.testing.assert_allclose(
            matrix_shifts[name], value * _MATRIX_SHIFT_FACTORS.get(name, 1.0),
            rtol=0, atol=0,
        )
    reference_descriptors = np.full_like(descriptors, np.nan)
    reference_heads = {name: np.full_like(value, np.nan) for name, value in heads.items()}
    reference = Path(__file__).parent / "fixtures" / "nn_xtb_water_reference.tsv"
    for line in reference.read_text().splitlines():
        fields = line.split()
        if fields[0] == "D":
            reference_descriptors[int(fields[1]), int(fields[2])] = float(fields[3])
        else:
            reference_heads[fields[1]][int(fields[2]), int(fields[3])] = float(fields[4])
    assert np.all(np.isfinite(reference_descriptors))
    for name, value in heads.items():
        assert np.all(np.isfinite(reference_heads[name]))
        np.testing.assert_allclose(value, reference_heads[name], atol=2e-14, rtol=2e-14)
    np.testing.assert_allclose(descriptors, reference_descriptors,
                               atol=2e-14, rtol=2e-14)


def test_water_overlaid_parameters_match_rust_reference():
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run parameter parity")
    overlay = NNXTBOverlay(model_name)
    numbers = (8, 1, 1)
    positions = np.array([
        [0.0, 0.0, 0.0], [1.4, 0.1, 0.25], [-0.35, 1.36, 0.2],
    ])
    state = build_nn_parameter_state(
        numbers, load_gfn2_parameters(),
        overlay.matrix_parameter_shifts(numbers, positions),
    )
    reference = Path(__file__).parent / "fixtures" / "nn_xtb_water_parameters.tsv"
    atom_fields = {
        "gam": (lambda a: state.elements[a].hubbard_hartree, 1.0),
        "gam3_raw": (lambda a: state.elements[a].hubbard_derivative_hartree, 0.1),
        "repa": (lambda a: state.elements[a].repulsion_exponent, 1.0),
        "repb": (lambda a: state.elements[a].effective_nuclear_charge, 1.0),
        "dpol_raw": (lambda a: state.elements[a].dipole_xc, 0.01),
        "qpol_raw": (lambda a: state.elements[a].quadrupole_xc, 0.01),
        "en": (lambda a: state.elements[a].electronegativity, 1.0),
        "rcov": (lambda a: state.atoms[a].covalent_radius_bohr, 0.75),
        "arad": (lambda a: state.atoms[a].d4_covalent_radius_bohr, 2.0),
        "mprad": (lambda a: state.elements[a].multipole_radius_bohr, 1.0),
        "mpvcn": (lambda a: state.elements[a].multipole_valence_coordination, 1.0),
    }
    for line in reference.read_text().splitlines():
        fields = line.split()
        if fields[0] == "P":
            atom, name, raw = int(fields[1]), fields[2], float(fields[3])
            value, factor = atom_fields[name]
            np.testing.assert_allclose(value(atom), raw * factor, atol=2e-12, rtol=2e-12)
        elif fields[0] == "S":
            atom, slot, name, raw = (int(fields[1]), int(fields[2]),
                                     fields[3], float(fields[4]))
            shell = state.elements[atom].shells[slot]
            actual, expected = {
                "lev": (shell.level_hartree, raw / EV_PER_HARTREE),
                "exp": (shell.slater_exponent, raw),
                "kcn": (shell.coordination_shift_hartree, raw * 0.1 / EV_PER_HARTREE),
                "poly": (shell.polynomial, raw * 0.01),
                "lpar": (shell.hubbard_scale, 1.0 + raw * 0.1),
                "third": (state.third_scales[atom][shell.label], raw),
            }[name]
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
        elif fields[0] == "G":
            name, raw = fields[1], float(fields[2])
            expected = raw * (0.01 if name == "enscale" else 1.0)
            np.testing.assert_allclose(state.globals[name], expected,
                                       atol=2e-12, rtol=2e-12)


def test_parameter_shift_coordinate_derivatives_match_finite_differences():
    torch = pytest.importorskip("torch")
    model_name = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model_name:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to run the derivative gate")
    from matrix_gfn2.nn_xtb_autograd import parameter_shifts_torch

    overlay = NNXTBOverlay(model_name)
    numbers = [8, 1, 1]
    xyz = np.array([
        [0.0, 0.0, 0.0], [1.4, 0.1, 0.25], [-0.35, 1.36, 0.2],
    ])
    expected = overlay.parameter_shifts(numbers, xyz)
    actual = parameter_shifts_torch(
        overlay, numbers, torch.tensor(xyz, dtype=torch.float64),
    )
    for name in expected:
        np.testing.assert_allclose(actual[name].detach().numpy(), expected[name],
                                   atol=2e-14, rtol=2e-14)
    adjoints = {
        "atom.gam": np.array([[1.0], [0.5], [-0.3]]),
        "global.ks": np.array([[0.2]]),
    }
    direction = np.array([[0.2, -0.4, 0.1], [0.3, 0.1, 0.0], [-0.2, 0.3, -0.1]])
    gradient, hvp = overlay.parameter_shift_vjp(
        numbers, xyz, adjoints, hessian_direction=direction,
    )
    epsilon = 1.0e-5

    def weighted(positions):
        shifts = overlay.parameter_shifts(numbers, positions)
        return sum(float(np.sum(shifts[name] * weight))
                   for name, weight in adjoints.items())

    finite_difference = (
        weighted(xyz + epsilon * direction)
        - weighted(xyz - epsilon * direction)
    ) / (2 * epsilon)
    np.testing.assert_allclose(np.sum(gradient * direction), finite_difference,
                               atol=1e-9, rtol=1e-8)
    jvp = overlay.parameter_shift_jvp(numbers, xyz, direction)
    for name, derivative in jvp.items():
        finite = (
            overlay.parameter_shifts(numbers, xyz + epsilon * direction)[name]
            - overlay.parameter_shifts(numbers, xyz - epsilon * direction)[name]
        ) / (2 * epsilon)
        np.testing.assert_allclose(derivative, finite, atol=2e-8, rtol=2e-6)
    plus = overlay.parameter_shift_vjp(numbers, xyz + epsilon * direction, adjoints)
    minus = overlay.parameter_shift_vjp(numbers, xyz - epsilon * direction, adjoints)
    np.testing.assert_allclose(hvp, (plus - minus) / (2 * epsilon),
                               atol=2e-7, rtol=2e-5)
