"""Independent derivative and covariance checks for the xtb 6.8 updates."""
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_gfn2.calculator import _tblite_mixer_rms
from matrix_gfn2.dispersion import (
    D4AtomModel, D4Parameters, D4ReferenceState, D4CoefficientDirection,
    SparseD4Result, smooth_dispersion_cutoff, prepare_d4_geometry_sparse,
    d4_two_body_sparse, d4_charge_potential_radial_direction,
    atm_three_body_energy_sparse, atm_three_body_energy_gradient_sparse,
)
from matrix_gfn2.gradients import (
    frozen_d4_two_body_gradient_sparse, frozen_d4_two_body_hessian_vector_product_sparse,
    atm_three_body_gradient_sparse, atm_three_body_hessian_vector_product_sparse,
)


def test_quadrupole_residual_is_full_tensor_norm_and_rotation_invariant():
    rng = np.random.default_rng(42)
    shell = rng.normal(size=7)
    dipole = rng.normal(size=(3, 3))
    q = rng.normal(size=(3, 3, 3))
    q = q + q.transpose(0, 2, 1)
    before = SimpleNamespace(dipoles_bohr=np.zeros_like(dipole), quadrupoles_bohr2=np.zeros_like(q))
    after = SimpleNamespace(dipoles_bohr=dipole, quadrupoles_bohr2=q)
    expected = np.sqrt((np.sum(shell**2) + np.sum(dipole**2) + np.sum(q**2)) / (7 + 9 + 18))
    assert _tblite_mixer_rms(np.zeros(7), before, shell, after) == pytest.approx(expected, abs=1e-15)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotated = SimpleNamespace(dipoles_bohr=dipole @ rotation.T,
        quadrupoles_bohr2=np.einsum('ij,ajk,lk->ail', rotation, q, rotation))
    assert _tblite_mixer_rms(np.zeros(7), before, shell, rotated) == pytest.approx(expected, abs=2e-15)


def test_native_resident_mixer_matches_full_tensor_norm():
    from matrix_gfn2 import GFN2Calculator
    calc = GFN2Calculator(('O', 'H', 'H'), scf_convergence_mode='tblite')
    xyz = np.array(((0., 0., 0.), (.9572, 0., .08), (-.239987, .927297, -.03)))
    calc.evaluate(xyz)
    context = calc._active_native_context
    initial_density = np.eye(context.size) * (8. / context.size)
    context.scf_state_fock(initial_density)
    before = tuple(np.array(x, copy=True) for x in context.last_scf_state()[0])
    result = context.resident_diis(initial_density, electrons=8, multiplicity=1,
        temperature_kelvin=300., wavefunction_tolerance=1e-12,
        energy_tolerance=1e-12, maximum_cycles=1, mixer_tolerance=1e-12)
    after = context.last_scf_state()[0]
    full_squared = sum(np.sum((after[i] - before[i])**2) for i in (0, 2, 3))
    count = before[0].size + before[2].size + 6 * len(before[3])
    assert result[-2] == pytest.approx(np.sqrt(full_squared / count), rel=2e-14)


@pytest.mark.parametrize('r', [4.94, 4.95, 4.963, 4.98, 4.999, 5., 5.01])
def test_switch_value_first_and_second_derivatives(r):
    value, first, second = smooth_dispersion_cutoff(np.array([r]), 5.)
    step = 1e-6
    vp, fp, _ = smooth_dispersion_cutoff(np.array([r + step]), 5.)
    vm, fm, _ = smooth_dispersion_cutoff(np.array([r - step]), 5.)
    np.testing.assert_allclose(first, (vp-vm)/(2*step), atol=1e-6, rtol=2e-7)
    np.testing.assert_allclose(second, (fp-fm)/(2*step), atol=.13 if r in (4.95, 5.) else 1e-4, rtol=1e-6)
    if r in (4.95, 5.):
        np.testing.assert_allclose(first, 0., atol=1e-20)
        np.testing.assert_allclose(second, 0., atol=1e-9)


def _d4(xyz):
    model = D4AtomModel(4., .2, 1.1, (D4ReferenceState(1., 0., (1., 2.)),))
    parameters = D4Parameters((.5, .5), s10=.3)
    prepared = prepare_d4_geometry_sparse(xyz, np.ones(len(xyz)), (model,)*len(xyz), parameters, cutoff_bohr=5.)
    return d4_two_body_sparse(np.zeros(len(xyz)), prepared, parameters), prepared, parameters


@pytest.mark.parametrize('r', [4.94, 4.963, 4.98, 4.997, 5.003])
def test_switched_d4_energy_gradient_hvp_and_charge_response(r):
    xyz = np.array(((0., 0., 0.), (r, 0., 0.)))
    direction = np.array(((.1, -.2, .3), (-.4, .1, -.2)))
    d4, prepared, parameters = _d4(xyz)
    options = dict(s10=.3)
    gradient = frozen_d4_two_body_gradient_sparse(xyz, d4, **options)
    hvp = frozen_d4_two_body_hessian_vector_product_sparse(xyz, direction, d4, **options)
    step = 1e-6
    plus, pp, _ = _d4(xyz + step*direction)
    minus, pm, _ = _d4(xyz - step*direction)
    assert np.sum(gradient*direction) == pytest.approx((plus.energy_hartree-minus.energy_hartree)/(2*step), abs=3e-12, rel=2e-7)
    numerical = (frozen_d4_two_body_gradient_sparse(xyz+step*direction, plus, **options)
                 - frozen_d4_two_body_gradient_sparse(xyz-step*direction, minus, **options))/(2*step)
    np.testing.assert_allclose(hvp, numerical, atol=2e-10, rtol=2e-7)
    analytic_qr = d4_charge_potential_radial_direction(xyz, direction, np.zeros(2), prepared, parameters)
    np.testing.assert_allclose(analytic_qr,
        (plus.charge_derivative_hartree-minus.charge_derivative_hartree)/(2*step), atol=2e-11, rtol=2e-7)
    if r > 5.:
        assert d4.energy_hartree == 0.
        np.testing.assert_array_equal(gradient, 0.)


def _atm_pair(xyz):
    rows, columns = np.tril_indices(3, -1)
    return SparseD4Result(0., np.zeros(3), np.zeros(3), rows, columns,
        np.array([3., 4., 5.]), np.array([6., 8., 10.]), np.zeros(3), np.zeros(3), 0.)


@pytest.mark.parametrize('r', [4.94, 4.963, 4.98, 4.997, 5.003])
@pytest.mark.parametrize('equilateral', [False, True])
def test_atm_switch_energy_gradient_hvp_native_and_fallback(r, equilateral, monkeypatch):
    import matrix_gfn2.gradients as gradients
    xyz = np.array(((0., 0., 0.), (r, 0., 0.), (1.5, 2.8, .2)))
    direction = np.array(((.1, -.2, .3), (-.4, .1, -.2), (.3, .2, -.1)))
    if equilateral:
        xyz[2] = (r/2, np.sqrt(3.)*r/2, 0.)
    pair = _atm_pair(xyz)
    listed = atm_three_body_energy_sparse(xyz, pair, cutoff_bohr=5.)
    fused = atm_three_body_energy_gradient_sparse(xyz, pair, cutoff_bohr=5.)
    assert fused.energy_hartree == pytest.approx(listed.energy_hartree, rel=2e-12, abs=1e-20)
    jac = np.zeros((3, 3, 3))
    gradient = atm_three_body_gradient_sparse(xyz, pair, listed, jac)
    np.testing.assert_allclose(fused.explicit_gradient_hartree_per_bohr, gradient, atol=1e-18)
    zeros = np.zeros(3)
    coefficient = D4CoefficientDirection(pair.rows, pair.columns, zeros, zeros, zeros, zeros, zeros, zeros)
    args = (xyz, direction, pair, coefficient, listed, np.ones(3), np.ones(3))
    hvp = atm_three_body_hessian_vector_product_sparse(*args)
    monkeypatch.setattr(gradients, '_gfn2_native', None)
    fallback = atm_three_body_hessian_vector_product_sparse(*args)
    np.testing.assert_allclose(hvp, fallback, atol=1e-17, rtol=2e-13)
    step = 1e-6
    plus = atm_three_body_energy_sparse(xyz+step*direction, pair, cutoff_bohr=5.)
    minus = atm_three_body_energy_sparse(xyz-step*direction, pair, cutoff_bohr=5.)
    assert np.sum(gradient*direction) == pytest.approx((plus.energy_hartree-minus.energy_hartree)/(2*step), abs=2e-14, rel=2e-7)
    numerical = (atm_three_body_gradient_sparse(xyz+step*direction, pair, plus, jac)
                 - atm_three_body_gradient_sparse(xyz-step*direction, pair, minus, jac))/(2*step)
    np.testing.assert_allclose(hvp, numerical, atol=3e-12, rtol=3e-7)
    np.testing.assert_allclose(gradient.sum(axis=0), 0., atol=1e-19)


@pytest.mark.parametrize('native', [True, False])
def test_switched_full_d4_atm_hvp_includes_coordination_response(native, monkeypatch):
    import matrix_gfn2.gradients as gradients
    from matrix_gfn2.kernels import d4_coordination_sparse
    from matrix_gfn2.dispersion import d4_coefficient_direction
    from matrix_gfn2.gradients import (
        coordination_response_gradient_sparse,
        coordination_number_directional_derivative_sparse,
        d4_two_body_hessian_vector_product_sparse,
    )
    xyz = np.array(((0., 0., 0.), (4.978, 0., 0.), (1.5, 2.8, .2)))
    direction = np.array(((.1, -.2, .3), (-.4, .1, -.2), (.3, .2, -.1)))
    radii, en = np.full(3, 1.8), np.array([2., 2.5, 3.])
    model = D4AtomModel(4., .2, 1.1, (
        D4ReferenceState(0., -.2, (1., 2.)),
        D4ReferenceState(2., .1, (2., 3.)),
    ))
    models, parameters = (model,)*3, D4Parameters((.5, .5), s10=.3)
    def evaluate(points):
        cn, _ = d4_coordination_sparse(points, radii, en)
        prep = prepare_d4_geometry_sparse(points, cn, models, parameters, cutoff_bohr=5.)
        pair = d4_two_body_sparse(np.zeros(3), prep, parameters)
        atm = atm_three_body_energy_sparse(points, pair)
        gradient = frozen_d4_two_body_gradient_sparse(points, pair, s10=.3)
        gradient += coordination_response_gradient_sparse(pair.coordination_derivative_hartree,
            points, radii, electronegativities=en)
        gradient += atm_three_body_gradient_sparse(points, pair, atm, None,
            coordination_radii_bohr=radii, electronegativities=en)
        return pair, prep, atm, cn, gradient
    pair, prepared, atm, cn, gradient = evaluate(xyz)
    fused = atm_three_body_energy_gradient_sparse(xyz, pair)
    np.testing.assert_allclose(
        atm_three_body_gradient_sparse(xyz, pair, fused, None,
            coordination_radii_bohr=radii, electronegativities=en),
        atm_three_body_gradient_sparse(xyz, pair, atm, None,
            coordination_radii_bohr=radii, electronegativities=en), atol=1e-18)
    cn_dot = coordination_number_directional_derivative_sparse(xyz, direction, radii, electronegativities=en)
    coefficient = d4_coefficient_direction(np.zeros(3), np.zeros(3), cn, cn_dot, models, prepared)
    if not native:
        monkeypatch.setattr(gradients, '_gfn2_native', None)
    hvp = d4_two_body_hessian_vector_product_sparse(xyz, direction, pair,
        coefficient, cn_dot, radii, en, s10=.3)
    hvp += atm_three_body_hessian_vector_product_sparse(xyz, direction, pair,
        coefficient, atm, radii, en)
    step = 1e-6
    plus = evaluate(xyz + step*direction)
    minus = evaluate(xyz - step*direction)
    numerical = (plus[-1]-minus[-1])/(2*step)
    np.testing.assert_allclose(hvp, numerical, atol=3e-10, rtol=3e-7)
    de = (plus[0].energy_hartree + plus[2].energy_hartree
          - minus[0].energy_hartree - minus[2].energy_hartree)/(2*step)
    assert np.sum(gradient*direction) == pytest.approx(de, abs=1e-11, rel=3e-7)


def test_atm_fused_compatibility_fallback_keeps_original_pair_indices(monkeypatch):
    import matrix_gfn2.dispersion as dispersion
    xyz = np.array(((0., 0., 0.), (20., 0., 0.), (4., 0., 0.), (1., 2., .2)))
    rows, columns = np.tril_indices(4, -1)
    pair = SparseD4Result(0., np.zeros(4), np.zeros(4), rows, columns,
        np.arange(6.)+3., 2*(np.arange(6.)+3.), np.zeros(6), np.zeros(6), 0.)
    reference = atm_three_body_energy_gradient_sparse(xyz, pair, cutoff_bohr=5.)
    monkeypatch.setattr(dispersion, '_gfn2_native', SimpleNamespace(
        sparse_triangles=dispersion._gfn2_native.sparse_triangles))
    fallback = atm_three_body_energy_gradient_sparse(xyz, pair, cutoff_bohr=5.)
    actual = atm_three_body_gradient_sparse(xyz, pair, fallback, np.zeros((4, 4, 3)))
    assert fallback.energy_hartree == pytest.approx(reference.energy_hartree, abs=1e-18)
    np.testing.assert_allclose(actual, reference.explicit_gradient_hartree_per_bohr, atol=1e-18)


def test_switch_tail_bound_includes_attenuated_pairs_and_empty_graph():
    from matrix_gfn2.dispersion import d4_two_body
    model = D4AtomModel(4., .2, 1.1, (D4ReferenceState(1., 0., (1., 2.)),))
    parameters = D4Parameters((.5, .5))
    for distance in (4.97, 5.03):
        xyz = np.array(((0., 0., 0.), (distance, 0., 0.)))
        prepared = prepare_d4_geometry_sparse(xyz, np.ones(2), (model,)*2,
            parameters, cutoff_bohr=5.)
        sparse = d4_two_body_sparse(np.zeros(2), prepared, parameters)
        dense = d4_two_body(xyz, np.zeros(2), np.ones(2), (model,)*2, parameters)
        assert abs(sparse.energy_hartree-dense.energy_hartree) <= sparse.omitted_energy_bound_hartree
    prepared = prepare_d4_geometry_sparse(np.zeros((1, 3)), np.ones(1), (model,),
        parameters, cutoff_bohr=.01, cutoff_width_bohr=.05)
    empty = d4_two_body_sparse(np.zeros(1), prepared, parameters)
    assert empty.omitted_energy_bound_hartree == 0.
