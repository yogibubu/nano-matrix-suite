"""Complete KeyMaker ESALC-I Hessian/GF/GVPT2/IR route."""

from types import SimpleNamespace

from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator
from matrix_trinity.sparse_stencil import SparseModeContributionCache


def test_sparse_mode_contribution_cache_round_trip(tmp_path):
    cache = SparseModeContributionCache(tmp_path, namespace="qm-chart-v1")
    signature = cache.signature(np.eye(2), step=0.16, analytic_metric=True)
    f3 = np.array([[0.0, 1.25], [2.5, 0.0]])
    f4 = np.array([[3.0, 0.0], [0.0, 4.0]])
    g1 = np.zeros((2, 2))
    g2 = np.zeros((2, 2, 2))
    g2[1, 0, 1] = -0.75
    fields = dict(f3=f3, f4=f4, g1=g1, g2=g2,
                  logdet_first=0.1, determinant_second=0.2)
    cache.store(1, signature, fields)
    restored = cache.load(1, signature)
    for name in ("f3", "f4", "g1", "g2"):
        np.testing.assert_array_equal(restored[name], fields[name])
    assert restored["logdet_first"] == fields["logdet_first"]
    assert cache.load(1, "different") is None
    with np.load(tmp_path / "mode_0001.npz") as saved:
        np.testing.assert_array_equal(saved["f4_indices"][0], [0, 0, 1, 1])
        np.testing.assert_array_equal(saved["g2_indices"][0], [1, 0, 1, 1])


def test_symmetry_stencil_reuses_cartesian_hessian_and_dipole_jacobian():
    reference = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    inversion = SimpleNamespace(rotation=-np.eye(3), permutation=(2, 1))
    calls = []
    def evaluate(xyz):
        calls.append(np.asarray(xyz).copy())
        x = np.asarray(xyz).reshape(-1)
        # Covariant toy gradient and Hessian; the dipole Jacobian is invariant
        # under simultaneous inversion of all Cartesian components.
        return SimpleNamespace(
            gradient_hartree_per_bohr=x,
            hessian_hartree_per_bohr2=np.eye(6),
            dipole_derivatives_au_per_bohr=np.tile(np.eye(3), (1, 2)),
        )
    cached = SymmetryStencilEvaluator(evaluate, reference, np.ones(2), (inversion,))
    minus = reference + np.array([[0, 0.1, 0], [0, 0.1, 0]])
    plus = reference - np.array([[0, 0.1, 0], [0, 0.1, 0]])
    original = cached(minus)
    transformed = cached(plus)
    assert len(calls) == 1
    assert cached.reused == 1
    np.testing.assert_allclose(transformed.gradient_hartree_per_bohr, plus.reshape(-1))
    np.testing.assert_allclose(transformed.hessian_hartree_per_bohr2, np.eye(6))
    np.testing.assert_allclose(transformed.dipole_derivatives_au_per_bohr,
                               original.dipole_derivatives_au_per_bohr)


def test_symmetry_stencil_rejects_asymmetric_reference_instead_of_silent_fallback():
    reference = np.array([[0.0, 0.0, 0.0], [-1.0, 1e-6, 0.0], [1.0, 0.0, 0.0]])
    inversion = SimpleNamespace(rotation=np.diag((-1.0, -1.0, 1.0)),
                                permutation=(1, 3, 2))
    with pytest.raises(ValueError, match="does not preserve"):
        SymmetryStencilEvaluator(lambda _xyz: None, reference, np.array((16., 1., 1.)),
                                 (inversion,))


def test_symmetry_stencil_projects_displaced_point_stabilizer():
    reference = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    inversion = SimpleNamespace(rotation=-np.eye(3), permutation=(2, 1))
    action = np.zeros((6, 6))
    action[:3, 3:] = -np.eye(3)
    action[3:, :3] = -np.eye(3)
    odd = np.zeros((6, 6))
    odd[0, 1] = odd[1, 0] = 0.1
    odd -= action @ odd @ action.T

    def evaluate(xyz):
        hessian = np.eye(6) + odd
        hessian[0, 1] += 0.02
        return SimpleNamespace(
            gradient_hartree_per_bohr=np.ones(6),
            hessian_hartree_per_bohr2=hessian,
            dipole_derivatives_au_per_bohr=np.ones((3, 6)),
        )

    cached = SymmetryStencilEvaluator(evaluate, reference, np.ones(2), (inversion,))
    stretch = np.array([[-1.1, 0.0, 0.0], [1.1, 0.0, 0.0]])
    result = cached(stretch)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2,
                               result.hessian_hartree_per_bohr2.T)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2,
                               action @ result.hessian_hartree_per_bohr2 @ action.T)
    np.testing.assert_allclose(result.gradient_hartree_per_bohr,
                               action @ result.gradient_hartree_per_bohr)
    without_dipole = SymmetryStencilEvaluator(
        lambda xyz: SimpleNamespace(
            gradient_hartree_per_bohr=np.ones(6),
            hessian_hartree_per_bohr2=np.eye(6) + odd,
        ), reference, np.ones(2), (inversion,),
    )(stretch)
    assert not hasattr(without_dipole, "dipole_derivatives_au_per_bohr")
    np.testing.assert_allclose(without_dipole.hessian_hartree_per_bohr2, np.eye(6))


def test_property_stencil_restarts_from_only_negative_cached_point():
    from matrix_trinity import acquire_modal_property_derivatives_from_gradients

    reference = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    inversion = SimpleNamespace(rotation=-np.eye(3), permutation=(2, 1))
    available = []

    def cached_evaluator(xyz):
        displacement = float(xyz[0, 1])
        if displacement > 0:
            raise RuntimeError("positive point was never stored electronically")
        available.append(displacement)
        return SimpleNamespace(
            gradient_hartree_per_bohr=np.zeros(6),
            hessian_hartree_per_bohr2=np.eye(6),
            dipole_derivatives_au_per_bohr=np.tile(np.eye(3), (1, 2)),
        )

    evaluator = SymmetryStencilEvaluator(
        cached_evaluator, reference, np.ones(2), (inversion,),
    )
    tangent = np.array([[0.0], [1.0], [0.0], [0.0], [1.0], [0.0]])

    def property_gradient(s):
        xyz = reference.copy()
        xyz[:, 1] += s[0]
        return evaluator(xyz).dipole_derivatives_au_per_bohr @ tangent

    acquired = acquire_modal_property_derivatives_from_gradients(
        property_gradient, np.eye(1), component_count=3,
        step_dimensionless=0.16, single_mode_only=True,
    )
    assert available == [0.0, -0.16]
    assert evaluator.reused == 1
    np.testing.assert_allclose(acquired.first, [[0.0], [2.0], [0.0]])

import numpy as np
import pytest

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_core import load_keymaker_protocol_library
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import run_esalci_gvpt2_protocol
from matrix_trinity.keymaker_esalci_gvpt2 import (
    dipole_derivatives_from_values, symmetry_project_dipole_jacobian,
)
from matrix_trinity.keymaker_esalci_gvpt2 import run_esalci_gvpt2_single_mode_protocol
from matrix_trinity.keymaker_esalci_gvpt2 import run_esalci_gvpt2_analytic_metric_protocol
from matrix_trinity.keymaker_esalci_gvpt2 import run_esalci_gvpt2_smith_metric_protocol
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_geometry
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.gvpt2_spectroscopy import (
    SonicPropertyDerivatives, modal_property_derivatives_from_packed_mass_weighted,
)


def test_dipole_source_symmetry_projection_precedes_modal_differences():
    chart = np.diag((1.0, -1.0))
    vector = np.diag((-1.0, -1.0, 1.0))

    def noisy_dipole(s):
        x, y = s
        return np.array((0.3*y + 0.1*x*y + 0.02*x*x,
                         0.0, 1.0 + 0.2*x + 0.05*y*y + 0.04*y))

    projected = dipole_derivatives_from_values(
        noisy_dipole, np.eye(2), step_dimensionless=0.16,
        single_mode_only=True, symmetry_operations=((chart, vector),),
    )
    np.testing.assert_allclose(projected.first[:, 0], (0.0, 0.0, 0.2), atol=1e-12)
    np.testing.assert_allclose(projected.first[:, 1], (0.3, 0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(projected.second[0, 0, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(projected.second[2, 1, 1], 0.1, atol=1e-12)


def test_analytic_dipole_jacobian_is_projected_at_source():
    chart = np.diag((1.0, -1.0))
    vector = np.diag((-1.0, -1.0, 1.0))

    def noisy_jacobian(s):
        x, y = s
        return np.array(((0.03 + 0.1 * y, 0.3 + 0.1 * x),
                         (0.0, 0.0), (0.2 + 0.08 * x, 0.04 + 0.1 * y)))

    projected = symmetry_project_dipole_jacobian(
        noisy_jacobian, ((chart, vector),), 2,
    )
    np.testing.assert_allclose(projected(np.zeros(2)),
                               [[0.0, 0.3], [0.0, 0.0], [0.2, 0.0]], atol=1e-12)
    np.testing.assert_allclose(projected(np.array((0.1, 0.2)))[0, 0], 0.02,
                               atol=1e-12)


def test_raman_vcd_roa_source_actions_are_projected_before_differences():
    from matrix_trinity.keymaker_esalci_gvpt2 import (
        _symmetry_project_property_jacobian, _tensor_property_action,
    )

    chart = np.diag((1.0, -1.0))
    vector = np.diag((-1.0, -1.0, 1.0))
    for count, rank, axial, voigt in (
        (6, 2, False, True), (3, 1, True, False),
        (9, 2, True, False), (27, 3, False, False),
    ):
        source = np.arange(1, count * 2 + 1, dtype=float).reshape(count, 2)
        projected = _symmetry_project_property_jacobian(
            lambda _s: source, ((chart, vector),), 2, count,
            rank=rank, axial=axial, voigt=voigt,
        )(np.zeros(2))
        action = _tensor_property_action(vector, rank=rank, axial=axial, voigt=voigt)
        np.testing.assert_allclose(projected, action.T @ projected @ chart)


def test_symmetry_stencil_preserves_polarizability_jacobian():
    reference = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    inversion = SimpleNamespace(rotation=-np.eye(3), permutation=(2, 1))
    calls = []
    derivative = np.arange(36, dtype=float).reshape(6, 6)
    def evaluate(xyz):
        calls.append(np.asarray(xyz).copy())
        return SimpleNamespace(
            gradient_hartree_per_bohr=np.zeros(6),
            hessian_hartree_per_bohr2=np.eye(6),
            polarizability_derivatives_au_per_bohr=derivative,
        )
    cached = SymmetryStencilEvaluator(evaluate, reference, np.ones(2), (inversion,))
    shift = np.array([[0.0, 0.1, 0.0], [0.0, 0.1, 0.0]])
    cached(reference + shift)
    transformed = cached(reference - shift)
    assert len(calls) == 1
    assert transformed.polarizability_derivatives_au_per_bohr.shape == (6, 6)



def _linear_body_fixed_water():
    masses = np.array((16.0, 1.0, 1.0))
    reference = np.array(((0.0, 0.0, 0.0), (0.0, 1.4, 1.1), (0.0, -1.4, 1.1)))
    reference -= np.average(reference, axis=0, weights=masses)
    tangents = np.zeros((3, 3, 3))
    tangents[0, 1] = (0.0, 1.4, 1.1)
    tangents[1, 2] = (0.0, -1.4, 1.1)
    tangents[2, 1] = (0.0, -1.1, 1.4)
    tangents[2, 2] = (0.0, 1.1, 1.4)
    j = tangents.reshape(3, 9).T
    rigid = np.column_stack(
        [np.tile(axis, (3, 1)).reshape(-1) for axis in np.eye(3)]
        + [np.cross(axis, reference).reshape(-1) for axis in np.eye(3)]
    )
    mass = np.diag(np.repeat(masses, 3))
    j -= rigid @ np.linalg.solve(rigid.T @ mass @ rigid, rigid.T @ mass @ j)
    b = np.linalg.solve(j.T @ mass @ j, j.T @ mass)
    force = np.diag((0.05, 0.06, 0.08))
    cartesian_hessian = b.T @ force @ b
    calls = []

    def geometry(s):
        return reference + (j @ s).reshape(3, 3)

    def evaluator(xyz_angstrom):
        xyz = np.asarray(xyz_angstrom) / BOHR_TO_ANGSTROM
        calls.append(xyz.copy())
        return SimpleNamespace(
            gradient_hartree_per_bohr=cartesian_hessian @ (xyz - reference).reshape(-1),
            hessian_hartree_per_bohr2=cartesian_hessian,
            dipole_derivatives_au_per_bohr=j.T,
        )

    return masses, b, geometry, evaluator, calls


def test_keymaker_rejects_oversized_basis_before_qm_calls():
    masses, b, geometry, evaluator, calls = _linear_body_fixed_water()
    with pytest.raises(ValueError, match="before electronic acquisition"):
        run_esalci_gvpt2_protocol(
            atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
            frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
            max_quanta=4, max_states=20, polyad_selection_policy="fixed",
        )
    assert calls == []


def test_keymaker_adaptive_polyad_protocol_uses_ir_convergence() -> None:
    masses, b, geometry, evaluator, _calls = _linear_body_fixed_water()
    result = run_esalci_gvpt2_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        b_matrix_at_s=lambda s: b,
        b_prime_cartesian_at_s=lambda s: np.zeros((3, 9, 9)),
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        resonance_policy="none", quartic_policy="semidiagonal_analytic_metric",
        polyad_selection_policy="adaptive", polyad_target_max_quanta=2,
        polyad_energy_tolerance_cm=0.01, polyad_ir_tolerance_km_mol=0.01,
        max_states=30, include_rovibrational=False,
    )
    assert result.gvpt2.diagnostics["adaptive_target_count"] == 9
    assert result.gvpt2.diagnostics["adaptive_observable_tolerance"] == 0.01
    assert np.all(np.isfinite(result.spectrum.ir_intensities_km_mol))


def test_eckart_geometry_removes_displacement_dependent_rigid_motion():
    masses, _, geometry, _, _ = _linear_body_fixed_water()

    def moved(s):
        xyz = geometry(s)
        angle = 0.4 * s[0] - 0.2 * s[1]
        c, t = np.cos(angle), np.sin(angle)
        rotation = np.array(((c, -t, 0), (t, c, 0), (0, 0, 1)))
        return xyz @ rotation.T + np.array((0.5 * s[2], -0.3 * s[0], 0.2 * s[1]))

    aligned = _eckart_geometry(moved, masses, 3)
    baseline = _eckart_geometry(geometry, masses, 3)
    for s in (np.zeros(3), np.array((0.03, -0.04, 0.02)),
              np.array((-0.06, 0.01, -0.03))):
        np.testing.assert_allclose(aligned(s), baseline(s), atol=1e-12)


def test_projected_cartesian_modes_ignore_rigid_hessian_contamination():
    masses, _, geometry, evaluator, _ = _linear_body_fixed_water()
    xyz = geometry(np.zeros(3))
    hessian = evaluator(xyz * BOHR_TO_ANGSTROM).hessian_hartree_per_bohr2
    reference, clean_modes = _eckart_projected_cartesian_modes(hessian, xyz, masses, 3)
    rigid = np.tile(np.array((1.0, 0.0, 0.0)), 3)
    vibrational = clean_modes[:, 0]
    contaminated = hessian + 1e-4 * (
        np.outer(rigid, vibrational) + np.outer(vibrational, rigid)
    )
    actual, modes = _eckart_projected_cartesian_modes(contaminated, xyz, masses, 3)
    np.testing.assert_allclose(actual, reference, atol=1e-8)
    np.testing.assert_allclose(
        np.tile(np.eye(3)[0], 3) @ (modes * np.repeat(masses, 3)[:, None]),
        np.zeros(3), atol=1e-10,
    )


def test_analytic_eckart_chart_matches_numerical_cartesian_transform():
    masses, b, geometry, evaluator, _ = _linear_body_fixed_water()
    options = dict(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        b_matrix_at_s=lambda s: b,
        b_prime_cartesian_at_s=lambda s: np.zeros((3, 9, 9)),
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none",
        quartic_policy="semidiagonal_analytic_metric",
    )
    numerical = run_esalci_gvpt2_protocol(**options)
    analytic = run_esalci_gvpt2_protocol(**options, analytic_eckart_chart=True)
    assert numerical.rovibrational is not None
    assert analytic.rovibrational is not None
    np.testing.assert_allclose(
        analytic.rovibrational.delta_b_cm,
        numerical.rovibrational.delta_b_cm, atol=1e-5,
    )
    np.testing.assert_allclose(
        analytic.gvpt2.fundamentals_cm, numerical.gvpt2.fundamentals_cm, atol=1e-5,
    )
    np.testing.assert_allclose(
        analytic.spectrum.ir_intensities_km_mol,
        numerical.spectrum.ir_intensities_km_mol, atol=1e-5,
    )


def test_keymaker_acquires_raman_tensor_on_same_single_mode_stencil():
    masses, b, geometry, evaluator, _ = _linear_body_fixed_water()
    def polarizability_gradient(_s):
        value = np.zeros((6, 3))
        value[0, 0] = 1.0
        return value
    result = run_esalci_gvpt2_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        polarizability_gradient_at_s=polarizability_gradient,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none", quartic_policy="semidiagonal",
    )
    assert result.polarizability_derivatives is not None
    assert result.spectrum.polarizability_tensors_au is not None
    assert result.spectrum.raman_strength_ang6 is not None
    assert np.max(result.spectrum.raman_strength_ang6[1:]) > 0


def test_complete_esalci_route_uses_one_gf_basis_for_field_and_ir():
    masses, b, geometry, evaluator, calls = _linear_body_fixed_water()
    result = run_esalci_gvpt2_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none",
    )
    assert result.gf_frequency_residual_cm < 1e-5
    np.testing.assert_allclose(result.harmonic_gf.frequencies_cm,
                               result.gvpt2.frequencies_cm, atol=1e-5)
    assert result.acquired.acquisition["hessian_evaluations"] == 19
    assert result.acquired.acquisition["quartic_coverage"] == "complete F_ijkl"
    assert result.dipole_derivatives.first.shape == (3, 3)
    assert result.dipole_derivatives.second.shape == (3, 3, 3)
    assert result.dipole_derivatives.third.shape == (3, 3, 3, 3)
    assert result.spectrum.mechanical_correction == "curvilinear-second-order"
    assert np.all(result.spectrum.ir_intensities_km_mol[1:4] > 0)
    assert result.cartesian_evaluations == len(calls)
    assert result.cartesian_evaluations == 19


def test_explicit_single_mode_esalci_acquisition_uses_seven_qm_points():
    masses, b, geometry, evaluator, calls = _linear_body_fixed_water()
    result = run_esalci_gvpt2_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none", quartic_policy="semidiagonal",
    )
    assert result.acquired.acquisition["hessian_evaluations"] == 7
    assert result.acquired.acquisition["metric_evaluations"] == 7
    assert result.acquired.acquisition["quartic_coverage"] == "semidiagonal F_ijkk"
    assert result.cartesian_evaluations == len(calls) == 7

    via_keymaker = run_esalci_gvpt2_single_mode_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none",
    )
    assert via_keymaker.acquired.acquisition["hessian_evaluations"] == 7


def test_reference_hessian_is_symmetrized_before_gf_and_stencil():
    masses, b, geometry, evaluator, _ = _linear_body_fixed_water()
    reflection = np.diag((1.0, -1.0, 1.0))
    action = np.zeros((9, 9))
    for atom, partner in enumerate((0, 2, 1)):
        action[3 * atom:3 * atom + 3, 3 * partner:3 * partner + 3] = reflection

    def contaminated(xyz):
        original = evaluator(xyz)
        if np.max(abs(np.asarray(xyz) / BOHR_TO_ANGSTROM - geometry(np.zeros(3)))) < 1e-10:
            hessian = np.asarray(original.hessian_hartree_per_bohr2).copy()
            hessian[0, 1] += 1e-5
            hessian[1, 0] += 2e-5
            original.hessian_hartree_per_bohr2 = hessian
        return original

    options = dict(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none", include_rovibrational=False,
    )
    clean = run_esalci_gvpt2_single_mode_protocol(
        evaluator=evaluator,
        reference_symmetry_operations=((action, reflection),), **options,
    )
    projected = run_esalci_gvpt2_single_mode_protocol(
        evaluator=contaminated,
        reference_symmetry_operations=((action, reflection),), **options,
    )
    np.testing.assert_allclose(projected.harmonic_gf.frequencies_cm,
                               clean.harmonic_gf.frequencies_cm, atol=1e-8)
    np.testing.assert_allclose(projected.gvpt2.frequencies_cm,
                               clean.gvpt2.frequencies_cm, atol=1e-8)


def test_displaced_point_hessian_uses_its_stabilizer_before_stencil():
    masses, b, geometry, evaluator, _ = _linear_body_fixed_water()
    reflection = np.diag((1.0, -1.0, 1.0))
    action = np.zeros((9, 9))
    for atom, partner in enumerate((0, 2, 1)):
        action[3 * atom:3 * atom + 3, 3 * partner:3 * partner + 3] = reflection
    assert np.max(abs(action @ geometry(np.array((0.0, 0.0, 0.02))).ravel()
                      - geometry(np.array((0.0, 0.0, 0.02))).ravel())) < 1e-12
    noise = np.zeros((9, 9))
    noise[0, 1] = noise[1, 0] = 1e-4
    forbidden = noise - action.T @ noise @ action

    def contaminated(xyz):
        result = evaluator(xyz)
        point = np.asarray(xyz) / BOHR_TO_ANGSTROM
        if (np.max(abs(point - geometry(np.zeros(3)))) > 1e-8
                and np.max(abs(action @ point.ravel() - point.ravel())) < 1e-8):
            result.hessian_hartree_per_bohr2 += forbidden
        return result

    options = dict(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry,
        reference_symmetry_operations=((action, reflection),),
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none", include_rovibrational=False,
    )
    clean = run_esalci_gvpt2_single_mode_protocol(evaluator=evaluator, **options)
    projected = run_esalci_gvpt2_single_mode_protocol(evaluator=contaminated, **options)
    np.testing.assert_allclose(projected.gvpt2.energies_cm,
                               clean.gvpt2.energies_cm, atol=1e-8)


def test_keymaker_prefers_supplied_full_precision_modal_dipole_tensors():
    masses, b, geometry, evaluator, calls = _linear_body_fixed_water()
    options = dict(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none", quartic_policy="semidiagonal",
        include_rovibrational=False,
    )
    baseline = run_esalci_gvpt2_protocol(**options)
    calls.clear()
    seen = []

    def modal_provider(transform, frequencies):
        seen.append((transform.copy(), frequencies.copy()))
        first = baseline.dipole_derivatives.first.copy()
        second = baseline.dipole_derivatives.second.copy()
        third = baseline.dipole_derivatives.third.copy()
        third[0, 0, 0, 0] = 0.5
        return SonicPropertyDerivatives(first, second, third)

    result = run_esalci_gvpt2_protocol(**options, modal_dipole_derivatives=modal_provider)
    assert len(seen) == 1
    np.testing.assert_allclose(
        seen[0][0], result.acquired.acquisition["sonic_displacements_per_dimensionless_mode"],
    )
    np.testing.assert_allclose(seen[0][1], result.gvpt2.frequencies_cm)
    assert result.dipole_derivatives.third[0, 0, 0, 0] == 0.5
    assert result.cartesian_evaluations == len(calls) == 7
    assert not np.allclose(
        result.spectrum.ir_intensities_km_mol,
        baseline.spectrum.ir_intensities_km_mol,
    )


def test_keymaker_uses_reference_backend_modal_tensors_automatically():
    masses, b, geometry, evaluate, _ = _linear_body_fixed_water()
    seen = []

    def evaluator(xyz):
        value = evaluate(xyz)
        if np.allclose(np.asarray(xyz) / BOHR_TO_ANGSTROM, geometry(np.zeros(3))):
            def modal_provider(transform, frequencies):
                seen.append(frequencies.copy())
                tangent = np.column_stack([
                    (geometry(np.eye(3)[mode]) - geometry(np.zeros(3))).reshape(-1)
                    for mode in range(3)
                ])
                first = value.dipole_derivatives_au_per_bohr @ tangent @ transform
                second = np.zeros((3, 3, 3))
                third = np.zeros((3, 3, 3, 3))
                return SonicPropertyDerivatives(first, second, third)
            value.modal_dipole_derivatives = modal_provider
        return value

    result = run_esalci_gvpt2_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none", quartic_policy="semidiagonal",
        include_rovibrational=False,
    )
    assert len(seen) == 1
    np.testing.assert_allclose(seen[0], result.gvpt2.frequencies_cm)
    np.testing.assert_allclose(result.dipole_derivatives.second, 0)
    np.testing.assert_allclose(result.dipole_derivatives.third, 0)


def test_packed_full_precision_property_derivatives_recover_modal_tensors():
    frequencies = np.array([1000.0, 2000.0])
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    data = np.zeros((10, 3))  # D0, 2 D1, 3 D2, 4 D3
    data[1, 0] = 2 * gamma[0]
    data[2, 1] = 3 * gamma[1]
    data[4, 2] = 5 * gamma[1] * gamma[0]  # D2[1,0]
    data[7, 0] = 7 * gamma[1] * gamma[0]**2  # D3[1,0,0]
    parsed = modal_property_derivatives_from_packed_mass_weighted(
        data, frequencies, mode_signs=np.array([-1, 1]),
    )
    assert parsed.first[0, 0] == pytest.approx(-2)
    assert parsed.first[1, 1] == pytest.approx(3)
    assert parsed.second[2, 0, 1] == pytest.approx(-5)
    assert parsed.third[0, 1, 0, 0] == pytest.approx(7)


def test_analytic_metric_first_supplies_mixed_g2_from_single_mode_points():
    masses, b, geometry, evaluator, calls = _linear_body_fixed_water()
    reference = geometry(np.zeros(3))
    tangent = np.column_stack([
        (geometry(np.eye(3)[k]) - reference).reshape(-1) for k in range(3)
    ]).T.reshape(3, 3, 3)
    axes = np.eye(3)
    metric_first_calls = []

    def metric_first(s):
        metric_first_calls.append(np.asarray(s).copy())
        xyz = geometry(s)
        vectors = np.concatenate((tangent,
                                  np.stack([np.cross(axis, xyz) for axis in axes])))
        covariant = np.einsum("aic,i,bic->ab", vectors, masses, vectors)
        inverse = np.linalg.inv(covariant)
        first = np.zeros((6, 6, 3))
        for k in range(3):
            derivative = np.zeros_like(vectors)
            derivative[3:] = np.stack([
                np.cross(axis, tangent[k]) for axis in axes
            ])
            cov_prime = np.einsum("aic,i,bic->ab", derivative, masses, vectors)
            cov_prime += cov_prime.T
            first[:, :, k] = -inverse @ cov_prime @ inverse
        return first

    result = run_esalci_gvpt2_analytic_metric_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        metric_first_at_s=metric_first,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        max_quanta=2, resonance_policy="none",
    )
    assert result.acquired.acquisition["hessian_evaluations"] == 7
    assert result.acquired.acquisition["metric_evaluations"] == 7
    assert result.acquired.acquisition["metric_first_evaluations"] == 7
    assert result.acquired.acquisition["metric_second_coverage"] == (
        "complete G_ij,kl from G' single-mode differences"
    )
    assert result.cartesian_evaluations == len(calls) == 7
    assert len(metric_first_calls) == 7
    displacement = np.asarray(
        result.acquired.acquisition["sonic_displacements_per_dimensionless_mode"])
    expected = [np.zeros(3)] + [
        sign * 0.02 * displacement[:, k]
        for k in range(3) for sign in (-1, 1)
    ]
    assert all(any(np.allclose(s, target, atol=1e-12) for target in expected)
               for s in metric_first_calls)


def test_smith_definition_supplies_analytic_bprime_to_keymaker(monkeypatch):
    from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive, build_gic_b_matrix
    import matrix_zaff.bmatrix_derivative as derivative_module

    radius = 1.4
    reference = np.array(((0.0, 0.0, -radius / 2),
                          (0.0, 0.0, radius / 2)))
    primitive = GICPrimitive("P1", "bond", "STRETCH", "R", (1, 2))
    definition = GICDefinition(
        backend="test", point_group="Dinfh", symmetrize=False,
        target_rank=1, rank=1, candidate_count=1,
        reference_coordinates_angstrom=tuple(map(tuple, reference * BOHR_TO_ANGSTROM)),
        primitives=(primitive,),
        gics=(FrozenGIC("G1", "bond", "STRETCH", "A", "P1", "R(1,2)"),),
    )
    frozen_b = np.asarray(build_gic_b_matrix(definition).rows)
    hessian = 0.05 * np.outer(frozen_b[0], frozen_b[0])
    calls = []

    def geometry(s):
        r = radius + s[0]
        return np.array(((0.0, 0.0, -r / 2), (0.0, 0.0, r / 2)))

    def evaluator(xyz_angstrom):
        xyz = np.asarray(xyz_angstrom) / BOHR_TO_ANGSTROM
        calls.append(xyz.copy())
        return SimpleNamespace(
            gradient_hartree_per_bohr=hessian @ (xyz - reference).reshape(-1),
            hessian_hartree_per_bohr2=hessian,
            dipole_derivatives_au_per_bohr=np.vstack((np.zeros(6), np.zeros(6), frozen_b[0])),
        )

    options = dict(
        smith_definition=definition, atomic_numbers=np.array((1, 1)),
        masses_amu=np.ones(2), frozen_esalci_b=frozen_b,
        geometry_at_s=geometry, evaluator=evaluator, rotational_dof=2,
        step_dimensionless=0.02, max_quanta=2, resonance_policy="none",
    )
    result = run_esalci_gvpt2_smith_metric_protocol(**options)
    assert result.acquired.acquisition["metric_first_evaluations"] == 3
    assert result.cartesian_evaluations == len(calls) == 3
    assert result.acquired.acquisition["metric_second_coverage"] == (
        "complete G_ij,kl from G' single-mode differences"
    )

    original = derivative_module.build_sparse_gic_b_matrix_derivative

    def fallback(*args, **kwargs):
        from dataclasses import replace
        return replace(original(*args, **kwargs), numerical_fallback_primitives=("P1",))

    monkeypatch.setattr(derivative_module, "build_sparse_gic_b_matrix_derivative", fallback)
    with pytest.raises(ValueError, match="numerical fallback primitives"):
        run_esalci_gvpt2_smith_metric_protocol(**options)
    assert len(calls) == 3


def test_smith_metric_handles_mixed_length_and_angle_rows():
    from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive, build_gic_b_matrix

    masses = np.array((16.0, 1.0, 1.0))
    radius1, radius2, angle = 1.8, 1.82, 1.82

    def geometry(s):
        r1, r2, theta = radius1 + s[0], radius2 + s[1], angle + s[2]
        xyz = np.array(((0.0, 0.0, 0.0),
                        (0.0, r1 * np.sin(theta / 2), r1 * np.cos(theta / 2)),
                        (0.0, -r2 * np.sin(theta / 2), r2 * np.cos(theta / 2))))
        return xyz - np.average(xyz, axis=0, weights=masses)

    reference = geometry(np.zeros(3))
    primitives = (
        GICPrimitive("P1", "r1", "STRETCH", "R", (1, 2)),
        GICPrimitive("P2", "r2", "STRETCH", "R", (1, 3)),
        GICPrimitive("P3", "bend", "BEND", "A", (2, 1, 3)),
    )
    definition = GICDefinition(
        backend="test", point_group="C2v", symmetrize=False,
        target_rank=3, rank=3, candidate_count=3,
        reference_coordinates_angstrom=tuple(map(tuple, reference * BOHR_TO_ANGSTROM)),
        primitives=primitives,
        gics=tuple(FrozenGIC(
            f"G{index}", primitive.name, primitive.family, "A",
            primitive.identifier, primitive.gaussian_expression(),
        ) for index, primitive in enumerate(primitives, 1)),
    )
    native_b = np.asarray(build_gic_b_matrix(definition).rows)
    frozen_b = np.diag((1.0, 1.0, BOHR_TO_ANGSTROM)) @ native_b
    hessian = frozen_b.T @ np.diag((0.05, 0.06, 0.03)) @ frozen_b
    calls = []

    def evaluator(xyz_angstrom):
        xyz = np.asarray(xyz_angstrom) / BOHR_TO_ANGSTROM
        calls.append(xyz.copy())
        return SimpleNamespace(
            gradient_hartree_per_bohr=hessian @ (xyz - reference).reshape(-1),
            hessian_hartree_per_bohr2=hessian,
            dipole_derivatives_au_per_bohr=np.eye(3, 9),
        )

    result = run_esalci_gvpt2_smith_metric_protocol(
        smith_definition=definition, atomic_numbers=np.array((8, 1, 1)),
        masses_amu=masses, frozen_esalci_b=frozen_b,
        geometry_at_s=geometry, evaluator=evaluator,
        step_dimensionless=0.02, max_quanta=2, max_states=20,
        resonance_policy="none",
    )
    assert result.cartesian_evaluations == len(calls) == 7
    assert result.acquired.acquisition["metric_first_evaluations"] == 7
    assert np.max(abs(result.acquired.field.metric_first_sonic)) > 0
    assert np.max(abs(result.acquired.field.metric_second_sonic)) > 0
    baseline = run_esalci_gvpt2_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=frozen_b, geometry_at_s=geometry, evaluator=evaluator,
        step_dimensionless=0.02, max_quanta=2, max_states=20,
        resonance_policy="none", quartic_policy="semidiagonal",
    )
    np.testing.assert_allclose(
        result.acquired.field.metric_first_sonic,
        baseline.acquired.field.metric_first_sonic,
        rtol=2e-4, atol=1e-6,
    )


def test_esalci_route_rejects_a_chart_not_matching_its_frozen_b():
    masses, b, geometry, evaluator, calls = _linear_body_fixed_water()
    with pytest.raises(ValueError, match="B matrix and nonlinear chart disagree"):
        run_esalci_gvpt2_protocol(
            atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
            frozen_esalci_b=1.01 * b, geometry_at_s=geometry,
            evaluator=evaluator,
        )
    assert not calls


def test_keymaker_resolves_the_immutable_esalci_gvpt2_action():
    protocol = load_keymaker_protocol_library().resolve_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir",
    )
    assert protocol.protocol_id == "trinity-esalci-gvpt2-ir.v1"
    assert protocol.owner_api == "matrix_trinity.keymaker_esalci_gvpt2"
    assert protocol.action == "run_esalci_gvpt2_protocol"
    assert protocol.dependencies == ("sonic-soop-default.v1",)
    single = load_keymaker_protocol_library().resolve_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir_single_mode",
    )
    assert single.protocol_id == "trinity-esalci-gvpt2-ir-single-mode.v2"
    assert single.action == "run_esalci_gvpt2_single_mode_protocol"
    analytic_metric = load_keymaker_protocol_library().resolve_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir_analytic_metric",
    )
    assert analytic_metric.protocol_id == "trinity-esalci-gvpt2-ir-analytic-metric.v3"
    assert analytic_metric.action == "run_esalci_gvpt2_analytic_metric_protocol"
    smith_metric = load_keymaker_protocol_library().resolve_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir_smith_metric",
    )
    assert smith_metric.protocol_id == "trinity-esalci-gvpt2-ir-smith-metric.v4"
    assert smith_metric.action == "run_esalci_gvpt2_smith_metric_protocol"
    eckart = load_keymaker_protocol_library().resolve_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir_smith_metric_eckart",
    )
    assert eckart.protocol_id == "trinity-esalci-gvpt2-ir-smith-metric-eckart.v5"
    assert eckart.action == "run_esalci_gvpt2_smith_metric_eckart_protocol"


def test_dipole_value_stencil_recovers_all_cubic_mode_derivatives():
    def dipole(s):
        x, y, z = s
        return np.array((x + 2 * y + 3 * z + 4 * x * y + 5 * x * x * z,
                         6 * x * y * z + 7 * y**3,
                         8 * x**3))

    result = dipole_derivatives_from_values(dipole, np.eye(3), step_dimensionless=0.02)
    np.testing.assert_allclose(result.first[0], (1, 2, 3), atol=1e-10)
    assert result.second[0, 0, 1] == pytest.approx(4.0, abs=1e-10)
    assert result.third[0, 0, 0, 2] == pytest.approx(10.0, abs=1e-9)
    assert result.third[1, 0, 1, 2] == pytest.approx(6.0, abs=1e-9)
    assert result.third[1, 1, 1, 1] == pytest.approx(42.0, abs=1e-9)
    assert result.third[2, 0, 0, 0] == pytest.approx(48.0, abs=1e-9)


def test_single_mode_dipole_value_stencil_never_displaces_mode_pairs():
    calls = []

    def dipole(s):
        calls.append(np.asarray(s).copy())
        return np.array((s[0] + s[0] ** 3 + s[0] * s[1], 0.0, 0.0))

    result = dipole_derivatives_from_values(
        dipole, np.eye(2), step_dimensionless=0.16,
        single_mode_only=True,
    )
    assert len(calls) == 9
    assert all(np.count_nonzero(abs(s) > 1e-14) <= 1 for s in calls)
    assert result.second[0, 0, 1] == 0.0
    assert result.third[0, 0, 0, 0] == pytest.approx(6.0)


@pytest.mark.parametrize("selection", ("fixed", "adaptive"))
def test_keymaker_records_intensity_profile_and_configured_thresholds(selection):
    masses, b, geometry, evaluator, _calls = _linear_body_fixed_water()
    result = run_esalci_gvpt2_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=masses,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=evaluator,
        step_dimensionless=0.02, geometry_derivative_step_s=1e-3,
        resonance_policy="intensity", quartic_policy="complete",
        resonance_criteria={"energy_tolerance_cm": 0.75, "second_order_limit": 0.25},
        polyad_selection_policy=selection, max_quanta=2,
        polyad_target_max_quanta=2, max_states=35,
        polyad_energy_tolerance_cm=0.01, polyad_ir_tolerance_km_mol=0.01,
        include_rovibrational=False,
    )
    settings = result.gvpt2.diagnostics["resonance_screening"]
    assert settings["profile"] == "vp2td-intensity-v1"
    assert settings["energy_tolerance_cm"] == 0.75
    assert settings["second_order_limit"] == 0.25
    assert result.property_workers == 1
    assert result.property_worker_policy == "trinity.property-workers.v2"
    assert np.all(np.isfinite(result.spectrum.ir_intensities_km_mol))
