import numpy as np
import pytest

from matrix_zaff.sonic_nonbonded import SonicNonbondedRuntime
from matrix_zaff import native_kernels as native
from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM as B


def _data():
    return (np.array([[0., 0., 0.], [5., .2, 0.], [-1., 6., .3]]),
            np.array([-.3, .1, .2]), np.array([.8, .5, .5]),
            np.array([.001, .002, .0015]), np.array([1.5, 1.4, 1.3]))


def test_native_exppe_contact_limit_is_finite_and_repulsive():
    epsilon = np.array([0.0003, 0.0003])
    rmin_half = np.array([1.5, 1.5])
    pairs = np.array([[0, 1]])
    alpha = np.sqrt(160.0)
    expected = epsilon[0] * (np.exp(alpha) - 3.0 * np.exp(alpha / 2.0))
    energies = []
    for distance in (0.1, 0.01, 0.001):
        coordinates = np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
        energy, count = native.damped_exppe_energy(
            coordinates / B, epsilon, rmin_half, pairs, 12.0
        )
        assert count == 1
        assert np.isfinite(energy) and energy > 0.0
        energies.append(energy)
    assert energies[0] < energies[1] < energies[2] < expected
    assert energies[-1] == pytest.approx(expected, rel=0.01)


def test_fused_pair_kernel_matches_independent_native_energy_gradient_and_hvp():
    xyz, q, w, eps, rmin = _data()
    pairs, cutoff = np.array([[0, 1], [0, 2], [1, 2]]), 12.
    direction = np.linspace(-.3, .4, 9).reshape(3, 3)
    energy, gradient, product, nexp, ngauss = native.sonic_local_pairs(
        xyz, q, w, eps, rmin, pairs, cutoff, direction)
    ee, ge, ce = native.damped_exppe_energy_gradient(xyz * B, eps, rmin, pairs, cutoff)
    eg, gg, cg = native.gaussian_correction_energy_gradient(xyz, q, w, pairs)
    he, _ = native.damped_exppe_hessian_vector(xyz * B, eps, rmin, pairs, cutoff, direction)
    hg, _ = native.gaussian_correction_hessian_vector(xyz, q, w, pairs, direction)
    assert energy == pytest.approx(ee + eg, abs=1e-13)
    np.testing.assert_allclose(gradient, ge + gg, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(product, he + hg, atol=1e-12, rtol=1e-12)
    assert (nexp, ngauss) == (ce, cg)


@pytest.mark.parametrize("backend", ["direct_reference", "fmm"])
def test_total_nonbonded_derivatives_and_persistent_neighbor_state(backend):
    from matrix_zaff.nonbonded import _fmm_available
    if backend == "fmm" and not _fmm_available():
        pytest.skip("optional FMM unavailable")
    xyz, q, w, eps, rmin = _data()
    runtime = SonicNonbondedRuntime(eps, rmin, charges=q, widths_bohr=w,
                                    cutoff_angstrom=12., backend=backend)
    direction, step = np.linspace(-.3, .4, 9).reshape(3, 3), 1e-4
    value = runtime.evaluate(xyz, direction_bohr=direction)
    e_ref, g_ref, _ = native.direct_gaussian_energy_gradient(xyz, q, w)
    e_exp, g_exp, _ = native.damped_exppe_energy_gradient(
        xyz * B, eps, rmin, np.array([[0, 1], [0, 2], [1, 2]]), 12.)
    assert value.energy_hartree == pytest.approx(e_ref + e_exp, abs=1e-9)
    np.testing.assert_allclose(value.gradient_hartree_per_bohr,
                              (g_ref + g_exp).reshape(-1), atol=1e-9)
    plus, minus = runtime.evaluate(xyz + step * direction), runtime.evaluate(xyz - step * direction)
    assert value.gradient_hartree_per_bohr @ direction.reshape(-1) == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2 * step), abs=1e-8)
    np.testing.assert_allclose(value.hessian_vector_hartree_per_bohr,
                              (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2 * step),
                              atol=1e-8)
    assert runtime.neighbors.rebuild_count == 1
    assert runtime.neighbors.reuse_count == 2


def test_cutoff_crossing_inside_skin_refilters_each_geometry():
    xyz, q, w, eps, rmin = _data()
    runtime = SonicNonbondedRuntime(eps[:2], rmin[:2], charges=q[:2], widths_bohr=w[:2],
                                    cutoff_angstrom=3., neighbor_skin_bohr=2., backend="direct_reference")
    xyz = xyz[:2].copy()
    xyz[1] = [2.99 / B, 0., 0.]
    inside = runtime.evaluate(xyz)
    xyz[1] = [3.01 / B, 0., 0.]
    outside = runtime.evaluate(xyz)
    assert runtime.neighbors.rebuild_count == 1
    assert inside.execution["exppe_pair_count"] == 1
    assert outside.execution["exppe_pair_count"] == 0


def test_invalid_directions_and_no_quadratic_fallback(monkeypatch):
    import matrix_zaff.sonic_nonbonded as module
    xyz, q, w, eps, rmin = _data()
    with pytest.raises(ValueError, match="direction"):
        native.sonic_local_pairs(xyz, q, w, eps, rmin, np.array([[0, 1]]), 12., np.full((3, 3), np.nan))
    monkeypatch.setattr(module, "_fmm_available", lambda: False)
    with pytest.raises(RuntimeError, match="no quadratic fallback"):
        SonicNonbondedRuntime(eps, rmin, charges=q, widths_bohr=w, cutoff_angstrom=12.)
    with pytest.raises(ValueError, match="small reference"):
        SonicNonbondedRuntime(np.ones(129), np.ones(129), charges=np.zeros(129),
                             widths_bohr=np.ones(129), cutoff_angstrom=12., backend="direct_reference")


def test_complete_eeq_response_is_not_frozen_or_double_counted():
    from matrix_zaff.gfnff_eeq import GFNFFEEQModel
    xyz, _q, _w, eps, rmin = _data()
    model = GFNFFEEQModel(
        electronegativities_hartree=np.array([1.2, 1.34, 1.48]),
        cn_coefficients_hartree=np.array([.08, .11, .07]),
        gaussian_alpha_bohr2=np.array([1.10, 1.35, 1.22]),
        hardness_hartree=np.array([.42, .48, .45]),
        fragment_ids=np.zeros(3, dtype=int), fragment_charges=np.array([0.]),
        coordination_pairs=np.array([[0, 1], [0, 2], [1, 2]]),
        coordination_radii_bohr=np.array([2.45, 2.40, 2.55]),
        tolerance=2e-13, backend="direct")
    runtime = SonicNonbondedRuntime(eps, rmin, cutoff_angstrom=12.,
                                    backend="external_response", charge_response_operator=model)
    direction, step = np.linspace(-.3, .4, 9).reshape(3, 3), 1e-4
    value = runtime.evaluate(xyz, direction_bohr=direction)
    expected = model.evaluate(xyz)
    e_exp, g_exp, _ = native.damped_exppe_energy_gradient(
        xyz * B, eps, rmin, np.array([[0, 1], [0, 2], [1, 2]]), 12.)
    assert value.energy_hartree == pytest.approx(expected.energy_hartree + e_exp, abs=1e-12)
    np.testing.assert_allclose(value.gradient_hartree_per_bohr,
                              expected.gradient_hartree_per_bohr + g_exp.reshape(-1), atol=1e-12)
    plus, minus = runtime.evaluate(xyz + step * direction), runtime.evaluate(xyz - step * direction)
    np.testing.assert_allclose(value.hessian_vector_hartree_per_bohr,
                              (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2 * step),
                              atol=1e-8)
    assert not np.array_equal(model.evaluate(xyz + step * direction).charges, expected.charges)
    assert value.execution["charge_mode"] == "complete_response"
    assert value.execution["shared_local_radial_geometry"] is False
