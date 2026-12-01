"""Independent stationary-state checks of the complete analytic NN Hessian."""

import os
from unittest.mock import patch

import numpy as np
import pytest

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.nn_xtb import _MATRIX_SHIFT_FACTORS
from matrix_gfn2.nn_xtb_hessian import NNAnalyticResponse
from matrix_gfn2 import numerical_hessian, hessian_vector_product


@pytest.fixture
def nn_water():
    model = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL to validate the analytic NN Hessian")
    xyz = np.array([[0.02, 0.01, -0.063], [0.762, 0.03, 0.535], [-0.742, -0.02, 0.545]])
    calc = GFN2Calculator(["O", "H", "H"], nn_enabled=True, nn_model_path=model)
    return calc, xyz


def _stationary_adjoints(calc, xyz, shifts):
    with patch.object(calc.nn_overlay, "matrix_parameter_shifts", return_value=shifts):
        _, raw, _ = calc._nn_parameter_response_state(xyz)
    return {name: value / _MATRIX_SHIFT_FACTORS.get(name, 1.0) for name, value in raw.items()}


@pytest.mark.parametrize("block", ["geometry", "parameters"])
def test_all_head_responses_against_reconverged_stationary_adjoints(nn_water, block):
    calc, xyz = nn_water
    context = NNAnalyticResponse(calc, xyz)
    rng = np.random.default_rng(193)
    direction = rng.normal(size=xyz.shape) * 0.1
    dp = {name: rng.normal(size=value.shape) * 0.03 for name, value in context.shifts.items()}
    step = 2.0e-4
    if block == "geometry":
        analytic = context.head_response(coordinate_direction=direction)
        upper = _stationary_adjoints(calc, xyz + step * direction / ANGSTROM_TO_BOHR, context.shifts)
        lower = _stationary_adjoints(calc, xyz - step * direction / ANGSTROM_TO_BOHR, context.shifts)
    else:
        analytic = context.head_response(parameter_direction=dp)
        upper = _stationary_adjoints(calc, xyz, {k: v + step * dp[k] for k, v in context.shifts.items()})
        lower = _stationary_adjoints(calc, xyz, {k: v - step * dp[k] for k, v in context.shifts.items()})
    errors = {}
    for name in context.shifts:
        numerical = (upper[name] - lower[name]) / (2.0 * step)
        errors[name] = float(np.max(np.abs(analytic[name] - numerical)))
    assert max(errors.values()) < 2.0e-6, errors


def test_total_nn_hessian_is_analytic_and_matches_gradient_differences(nn_water):
    calc, xyz = nn_water
    original = calc._nn_fixed_parameter_point
    original_single_point = GFN2Calculator._single_point
    shifts = calc.nn_overlay.matrix_parameter_shifts(calc.atomic_numbers, xyz * ANGSTROM_TO_BOHR, charge=0.0, unpaired=0.0)

    def reference_only(positions, parameters, **kwargs):
        np.testing.assert_array_equal(positions, xyz * ANGSTROM_TO_BOHR)
        for name in shifts:
            np.testing.assert_array_equal(parameters[name], shifts[name])
        return original(positions, parameters, **kwargs)

    def reference_single_point(worker, positions, *args, **kwargs):
        np.testing.assert_array_equal(positions, xyz * ANGSTROM_TO_BOHR)
        overlay = worker._nn_development_overlay
        parameters = overlay.matrix_parameter_shifts(worker.atomic_numbers, positions)
        for name in shifts:
            np.testing.assert_array_equal(parameters[name], shifts[name])
        return original_single_point(worker, positions, *args, **kwargs)

    with patch.object(calc, "_nn_fixed_parameter_point", side_effect=reference_only), patch.object(
        GFN2Calculator, "_single_point", new=reference_single_point,
    ), patch.object(
        GFN2Calculator, "evaluate_nn_derivatives_development", side_effect=AssertionError("numerical derivative called"),
    ), patch.object(GFN2Calculator, "evaluate_nn_hessian_mixed_response_audit", side_effect=AssertionError("SCC probes called")):
        result = calc.evaluate_nn_hessian_analytic(xyz)
    step = 2.0e-4
    numeric = np.empty((xyz.size, xyz.size))
    for column in range(xyz.size):
        delta = np.zeros_like(xyz)
        delta.flat[column] = step / ANGSTROM_TO_BOHR
        upper = calc.evaluate(xyz + delta, compute_bond_orders=False).gradient_hartree_per_bohr
        lower = calc.evaluate(xyz - delta, compute_bond_orders=False).gradient_hartree_per_bohr
        numeric[:, column] = ((upper - lower) / (2.0 * step)).ravel()
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2, numeric, atol=5.0e-6, rtol=2.0e-5)
    assert result.reciprocity_error_hartree_per_bohr2 < 2.0e-7
    assert result.translational_residual_hartree_per_bohr2 < 2.0e-8
    assert result.maximum_cpscf_residual < 2.0e-9
    assert result.fixed_parameter_reciprocity_error_hartree_per_bohr2 < 2.0e-6
    gradient = calc.evaluate(xyz, compute_bond_orders=False).gradient_hartree_per_bohr
    for axis in np.eye(3):
        rotation = np.cross(axis, xyz * ANGSTROM_TO_BOHR)
        expected = np.cross(axis, gradient)
        np.testing.assert_allclose(
            (result.hessian_hartree_per_bohr2 @ rotation.ravel()).reshape(xyz.shape),
            expected, atol=3.0e-8, rtol=2.0e-5,
        )
    print({"atoms": ["O", "H", "H"],
           "maximum_error": float(np.max(np.abs(result.hessian_hartree_per_bohr2 - numeric))),
           "reciprocity": result.reciprocity_error_hartree_per_bohr2,
           "translation": result.translational_residual_hartree_per_bohr2,
           "cpscf": result.maximum_cpscf_residual})
    np.testing.assert_allclose(
        result.hessian_hartree_per_bohr2,
        result.fixed_parameter_hartree_per_bohr2 + result.mixed_parameter_hartree_per_bohr2
        + result.parameter_response_hartree_per_bohr2 + result.network_curvature_hartree_per_bohr2,
        atol=1.0e-14,
    )


@pytest.mark.parametrize("atoms,xyz", [
    (["C", "O", "H", "H"], [[0., 0., 0.], [1.21, 0.01, 0.], [-0.6, 0.94, 0.02], [-0.58, -0.93, -0.03]]),
    (["S", "H", "H"], [[0., 0., 0.], [1.32, 0.02, 0.03], [-0.1, 1.33, -0.04]]),
    (["N", "H", "H", "H"], [[0., 0., 0.13], [0.94, 0., -0.24], [-0.47, 0.81, -0.25], [-0.46, -0.82, -0.23]]),
])
def test_nn_hessian_chons_matrices(atoms, xyz):
    model = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model:
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL for CHONS analytic Hessian validation")
    calc = GFN2Calculator(atoms, nn_enabled=True, nn_model_path=model)
    xyz = np.asarray(xyz)
    result = calc.evaluate_nn_hessian_analytic(xyz)
    numeric = np.empty_like(result.hessian_hartree_per_bohr2)
    step = 2.0e-4
    for column in range(xyz.size):
        delta = np.zeros_like(xyz)
        delta.flat[column] = step / ANGSTROM_TO_BOHR
        upper = calc.evaluate(xyz + delta, compute_bond_orders=False).gradient_hartree_per_bohr
        lower = calc.evaluate(xyz - delta, compute_bond_orders=False).gradient_hartree_per_bohr
        numeric[:, column] = ((upper - lower) / (2.0 * step)).ravel()
    error = float(np.max(np.abs(result.hessian_hartree_per_bohr2 - numeric)))
    print({"atoms": atoms, "maximum_error": error,
           "reciprocity": result.reciprocity_error_hartree_per_bohr2,
           "translation": result.translational_residual_hartree_per_bohr2,
           "cpscf": result.maximum_cpscf_residual})
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2, numeric, atol=5.0e-6, rtol=3.0e-5)
    assert result.reciprocity_error_hartree_per_bohr2 < 2.0e-7
    assert result.translational_residual_hartree_per_bohr2 < 2.0e-8


def test_public_nn_hessian_routes_dispatch_analytic_without_numerical_fallback(nn_water):
    from types import SimpleNamespace
    from matrix_gfn2.workflows import sycart_numerical_hessian

    calc, xyz = nn_water
    matrix = np.diag(np.arange(1.0, 10.0))
    expected = SimpleNamespace(hessian_hartree_per_bohr2=matrix)
    plan = SimpleNamespace(atoms=calc.atoms, coordinates_angstrom=xyz,
                           basis=np.eye(9)[:, :3], irreps=("A", "A", "A"))
    with patch.object(GFN2Calculator, "evaluate_nn_hessian_analytic", return_value=expected) as analytic, patch.object(
        GFN2Calculator, "evaluate_nn_derivatives_development", side_effect=AssertionError("numerical fallback"),
    ), patch.object(GFN2Calculator, "evaluate_nn_hessian_mixed_response_audit", side_effect=AssertionError("SCC probes")):
        assert calc.evaluate_nn_hessian_mixed_response(xyz) is expected
        _, independent = calc.evaluate_independent_hessian(xyz)
        assert independent is expected
        np.testing.assert_array_equal(numerical_hessian(calc, xyz), matrix)
        hvp = hessian_vector_product(calc, xyz, np.ones_like(xyz))
        np.testing.assert_array_equal(hvp.product_hartree_per_bohr2.ravel(), matrix @ np.ones(9))
        assert hvp.gradient_evaluations == 0
        assert hvp.method == "analytic-NN-CPSCF-hessian"
        projected = sycart_numerical_hessian(calc, plan)
        np.testing.assert_array_equal(projected.hessian_hartree_per_coordinate2, matrix[:3, :3])
        assert analytic.call_count == 5


def test_fixed_parameter_reciprocity_is_checked_before_symmetrization(nn_water):
    from types import SimpleNamespace

    calc, xyz = nn_water
    worker = SimpleNamespace(ground_state_hessian=lambda _: SimpleNamespace(
        reciprocity_error_hartree_per_bohr2=3.0e-6))
    with patch("matrix_gfn2.nn_xtb_hessian.NNAnalyticResponse", return_value=SimpleNamespace(
        worker=worker, orbitals=None,
    )), pytest.raises(ArithmeticError, match="fixed-parameter NN Hessian violates reciprocity"):
        calc.evaluate_nn_hessian_analytic(xyz)


def test_tiopronin_full_analytic_matrix_directional_validation(tmp_path):
    from pathlib import Path
    model = os.environ.get("MATRIX_NNXTB_TEST_MODEL")
    if not model or os.environ.get("MATRIX_NNXTB_TEST_LARGE") != "1":
        pytest.skip("set MATRIX_NNXTB_TEST_MODEL and MATRIX_NNXTB_TEST_LARGE=1 for tiopronin")
    lines = (Path(__file__).parent / "fixtures/nn_xtb_tiopronin.xyz").read_text().splitlines()[2:]
    atoms = [line.split()[0] for line in lines]
    xyz = np.array([[float(v) for v in line.split()[1:4]] for line in lines])
    calc = GFN2Calculator(
        atoms, nn_enabled=True, nn_model_path=model,
        scf_energy_tolerance_hartree=1.0e-14,
        scf_wavefunction_tolerance_electron=1.0e-12,
        scf_mixer_tolerance=1.0e-11,
    )
    with patch.object(calc, "evaluate_nn_derivatives_development", side_effect=AssertionError("numerical fallback")):
        result = calc.evaluate_nn_hessian_analytic(xyz)
    np.savez(tmp_path / "tiopronin_nn_analytic_hessian.npz",
             hessian=result.hessian_hartree_per_bohr2, coordinates_angstrom=xyz,
             fixed=result.fixed_parameter_hartree_per_bohr2,
             mixed=result.mixed_parameter_hartree_per_bohr2,
             parameter=result.parameter_response_hartree_per_bohr2,
             curvature=result.network_curvature_hartree_per_bohr2)
    rng = np.random.default_rng(2011)
    errors = []
    for _ in range(3):
        direction = rng.normal(size=xyz.shape)
        direction /= np.linalg.norm(direction)
        step = 2.0e-4
        upper = calc.evaluate(xyz + step * direction / ANGSTROM_TO_BOHR, compute_bond_orders=False).gradient_hartree_per_bohr
        lower = calc.evaluate(xyz - step * direction / ANGSTROM_TO_BOHR, compute_bond_orders=False).gradient_hartree_per_bohr
        numerical = ((upper - lower) / (2 * step)).ravel()
        analytic = result.hessian_hartree_per_bohr2 @ direction.ravel()
        errors.append(float(np.max(np.abs(analytic - numerical))))
        np.testing.assert_allclose(analytic, numerical, atol=5.0e-6, rtol=5.0e-5)
    print({"molecule": "tiopronin", "shape": result.hessian_hartree_per_bohr2.shape,
           "maximum_directional_errors": errors,
           "reciprocity": result.reciprocity_error_hartree_per_bohr2,
           "translation": result.translational_residual_hartree_per_bohr2,
           "cpscf": result.maximum_cpscf_residual})
    assert result.reciprocity_error_hartree_per_bohr2 < 2.0e-7
    assert result.translational_residual_hartree_per_bohr2 < 2.0e-8
