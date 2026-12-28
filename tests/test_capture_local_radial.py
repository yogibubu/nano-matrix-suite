"""Independent force, symmetry and affine coefficient checks of local radial PES."""
import numpy as np
import pytest
from matrix_engines.exppe_gaussian import ExpPEGaussianModel, BOHR_ANGSTROM
from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
from matrix_kinetics.capture_pes import FragmentAngularGramChart
from matrix_kinetics.capture_local_orientation import gram_orientation_points
from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction, SignedLocalRadialCorrection, fit_local_radial_coefficients


def example():
    a = np.array([[-.7, 0., 0.], [.7, 0., 0.], [0., .5, 0.]])
    b = np.array([[3., .3, -.3], [3.2, .5, .5]])
    x = np.concatenate((a, b)); chart = FragmentAngularGramChart(((0, 1, 2), (3, 4)))
    extent = sum(np.mean(np.sum((g-g.mean(0))**2, axis=1)) for g in (a, b))
    q, jac = chart.jets(x[None])
    angular, _ = gram_orientation_points(q, jac, np.ones(q.shape[1]), 6, extent)
    centers = np.repeat(angular, 2, axis=0); centers[1, 1:] += .2
    native = ExpPEGaussianModel(('H', 'S', 'H', 'O', 'H'), [0, 0, 0, 1, 1],
        [0.]*5, [.4]*5, [], [], [], [])
    model = LocalAnalyticRadialInteraction(MappedExpPEGaussianModel(native.atoms, (), native),
        chart, centers, np.array([.6, .8]), np.array([[0, 3], [2, 3]]), 2.,
        np.array([[.001, .0003, .0002], [.0007, .0002, .0001]]),
        ((0, 1, 2, 3, 4), (2, 1, 0, 3, 4)), extent)
    return model, x


def test_local_radial_forces_symmetry_and_serialization():
    model, x = example(); e, g = model.cartesian_energy_gradient(x)
    for k in range(x.size):
        step = np.zeros(x.size); step[k] = 1e-5*BOHR_ANGSTROM
        step = step.reshape(x.shape)
        fd = (model((x+step)[None])[0]-model((x-step)[None])[0])/2e-5
        np.testing.assert_allclose(fd, g.ravel()[k], atol=2e-11, rtol=2e-6)
    p = [2, 1, 0, 3, 4]; ep, gp = model.cartesian_energy_gradient(x[p])
    np.testing.assert_allclose(ep, e, atol=1e-15)
    np.testing.assert_allclose(gp, g[p], atol=1e-14)
    replay = LocalAnalyticRadialInteraction.from_dict(model.to_dict())
    assert replay.potential_id == model.potential_id
    np.testing.assert_array_equal(replay.cartesian_energy_gradient(x)[1], g)
    np.testing.assert_allclose(g.sum(0), 0., atol=1e-14)
    np.testing.assert_allclose(np.cross(x, g).sum(0), 0., atol=1e-14)
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    q, jac = model.chart.jets(x[None])
    zero = EnvelopedHermiteResidual(q, jac, np.zeros(1+x.size), np.ones(q.shape[1]), 0., 1.,
        reflection=(1.,)*q.shape[1], envelope_indices=(0,), envelope_feature_power=-4)
    wrapped = ScanCompletedPairInteraction(PairResidualInteraction(model, model.chart, zero), ())
    loaded = ScanCompletedPairInteraction.from_dict(wrapped.to_dict())
    np.testing.assert_allclose(loaded(x[None]), [e], atol=1e-15)
    np.testing.assert_allclose(loaded.cartesian_energy_gradient(x)[1], g, atol=1e-15)


def test_native_positive_linear_solver_fits_energies_and_forces_and_excludes_controls():
    model, x = example(); geometries = np.repeat(x[None], 12, axis=0)
    geometries[:, 3:, 0] += np.linspace(-.2, 1., 12)[:, None]
    frames = np.broadcast_to(np.eye(15), (len(geometries), 15, 15))
    truth = model.predict_jets(geometries, frames)
    model.coefficients = np.zeros_like(model.coefficients)
    with pytest.raises(ValueError, match='construction labels'):
        fit_local_radial_coefficients(model, geometries, frames, truth,
            source_roles=['qm_validation']*len(geometries))
    fitted, report = fit_local_radial_coefficients(model, geometries, frames, truth,
        source_roles=['qm_training']*len(geometries))
    assert report['converged']
    assert report['training_energy_max'] < 1e-4
    assert report['training_gradient_max'] < 1e-4
    assert np.all(fitted.coefficients >= 0)


def test_signed_correction_preserves_full_zero_baseline_and_conservative_forces():
    basis, x = example()
    record = basis.electrostatic.to_dict()
    record['model'].update(exppe_pairs=[[0, 3, 0], [2, 3, 0]], epsilon_hartree=[.001],
                           r_min_angstrom=[3.], alpha=[12.])
    common = MappedExpPEGaussianModel.from_dict(record)
    basis.coefficients[:] = 0.
    field = SignedLocalRadialCorrection(common, basis, np.zeros_like(basis.coefficients))
    np.testing.assert_array_equal(field(x[None]), common(x[None]))
    np.testing.assert_array_equal(field.cartesian_energy_gradient(x)[1], common.cartesian_energy_gradient(x)[1])
    field.coefficients = np.array([[-.0004, .0002, -.0003], [.0001, -.0002, .0003]])
    e, g = field.cartesian_energy_gradient(x)
    for k in range(x.size):
        delta = np.zeros(x.size); delta[k] = 1e-5*BOHR_ANGSTROM
        delta = delta.reshape(x.shape)
        fd = (field((x+delta)[None])[0]-field((x-delta)[None])[0])/2e-5
        np.testing.assert_allclose(fd, g.ravel()[k], atol=2e-10, rtol=2e-6)
    np.testing.assert_allclose(field(-x[None]), [e], atol=1e-15)
    np.testing.assert_allclose(field.cartesian_energy_gradient(-x)[1], -g, atol=1e-15)
    restored = SignedLocalRadialCorrection.from_dict(field.to_dict())
    assert restored.potential_id == field.potential_id
    np.testing.assert_array_equal(restored.cartesian_energy_gradient(x)[1], g)
