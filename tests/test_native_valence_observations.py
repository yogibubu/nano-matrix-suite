"""Analytic SPF observation adapters and reuse of the resident E/G/H fitter."""
import numpy as np
import pytest
from matrix_chem import BOHR_TO_ANGSTROM as BOHR
from matrix_dvr.internal_tree import InternalTreeChart
from matrix_architect.asymptotic_pic import AsymptoticPicFactor, AsymptoticPicCorrection
from matrix_architect.native_valence_energy_fit import NativeValenceEnergySurface
from matrix_architect.native_valence_observations import NativeValenceCorrectionDesign
from matrix_architect.native_multi_anchor_fit import native_egh_observation_block, fit_native_observation_blocks


def setup():
    chart = InternalTreeChart((0, 1, 2), ((), (0,), (0, 1)))
    q = np.array([1.0, 1.0, 1.8])
    g = np.array([0.001, 0.001, -0.002])
    h = np.array([[1.8, .03, .04], [.03, 1.8, .04], [.04, .04, .15]])
    return chart, q, g, h


@pytest.mark.parametrize('radial', ['spf_inverse_distance', 'morse'])
def test_analytic_hessian_matches_cartesian_gradient_difference(radial):
    chart, q, g, h = setup()
    # The legacy identifier is intentionally obtained from the default surface.
    kwargs = {} if radial == 'morse' else dict(radial_representation=radial)
    factors = [(AsymptoticPicFactor(0, 'inverse_distance', 4),),
               (AsymptoticPicFactor(0, 'inverse_distance', 2), AsymptoticPicFactor(2, 'native', 1))]
    surface = NativeValenceEnergySurface(chart.primitives, q, g, h, 1.,
        [AsymptoticPicCorrection(c, f) for c, f in zip([.2, -.1], factors)], **kwargs)
    xyz = chart.geometry(q + [.08, -.06, .13])
    point = surface(xyz)
    step = 2e-6
    numerical = np.column_stack([
        (surface.energy_gradient(xyz + d.reshape(xyz.shape))[1].ravel()
         - surface.energy_gradient(xyz - d.reshape(xyz.shape))[1].ravel()) / (2 * step)
        for d in np.eye(xyz.size) * step])
    np.testing.assert_allclose(point.hessian_hartree_per_bohr2 / BOHR**2, numerical, atol=2e-8)
    np.testing.assert_allclose(point.gradient_hartree_per_bohr / BOHR,
                               surface.energy_gradient(xyz)[1].ravel(), atol=1e-14)


def test_spf_column_combination_and_tied_fit(tmp_path):
    chart, q, g, h = setup()
    parent = NativeValenceEnergySurface(chart.primitives, q, g, h, 1.,
                                       radial_representation='spf_inverse_distance')
    factors = tuple((AsymptoticPicFactor(i, 'inverse_distance', k),)
                    for i in [0, 1] for k in [3, 4]) + (
        (AsymptoticPicFactor(0, 'inverse_distance', 1), AsymptoticPicFactor(1, 'inverse_distance', 1),
         AsymptoticPicFactor(2, 'native', 1)),)
    coefficients = np.array([-.2, .15, -.2, .15, .04])
    source = NativeValenceEnergySurface(chart.primitives, q, g, h, 1.,
        [AsymptoticPicCorrection(c, f) for c, f in zip(coefficients, factors)],
        radial_representation='spf_inverse_distance')
    kernel = NativeValenceCorrectionDesign(parent, factors)
    blocks = []
    for i, delta in enumerate([[.05, -.08, .12], [-.07, .04, -.1], [.1, .12, .08]]):
        xyz = chart.geometry(q + delta)
        e, grad, hes = kernel.value(xyz)
        actual, base = source(xyz), parent(xyz)
        np.testing.assert_allclose(e @ coefficients, actual.energy_hartree - base.energy_hartree, atol=1e-14)
        np.testing.assert_allclose(grad @ coefficients,
            (actual.gradient_hartree_per_bohr - base.gradient_hartree_per_bohr) / BOHR, atol=1e-13)
        np.testing.assert_allclose(hes @ coefficients,
            (actual.hessian_hartree_per_bohr2 - base.hessian_hartree_per_bohr2) / BOHR**2, atol=1e-12)
        blocks.append(native_egh_observation_block(parent, factors, xyz, name=str(i), source_sha256='a'*64,
            coordinate_id='Cartesian_A', target_energy=actual.energy_hartree,
            target_gradient=actual.gradient_hartree_per_bohr / BOHR,
            target_hessian=actual.hessian_hartree_per_bohr2 / BOHR**2,
            energy_tolerance=1e-9, gradient_tolerance=1e-9, hessian_tolerance=1e-9))
    fitted, report = fit_native_observation_blocks(parent, factors, blocks,
        cache_directory=tmp_path / "fit", tie_permutations=[(1, 0, 2)])
    assert report['calibration_passed']
    assert len(report['coefficient_groups']) == 3
    assert not report['physical_field_qualified']
    restored = NativeValenceEnergySurface.load(tmp_path / 'fit' / 'fitted-native.json')
    xyz = chart.geometry(q + [.06, .09, -.11])
    np.testing.assert_allclose(restored(xyz).hessian_hartree_per_bohr2,
                               source(xyz).hessian_hartree_per_bohr2, atol=1e-12)
    assert fitted.energy(xyz) == pytest.approx(source.energy(xyz), abs=1e-13)

@pytest.mark.parametrize('radial', ['spf_inverse_distance', 'switched_native_products'])
def test_batched_values_match_scalar_owner(radial):
    chart, q, g, h = setup()
    surface = NativeValenceEnergySurface(chart.primitives, q, g, h, 1.,
        [AsymptoticPicCorrection(-.3, (AsymptoticPicFactor(0,'inverse_distance',6),)),
         AsymptoticPicCorrection(.1, (AsymptoticPicFactor(0,'inverse_distance',2),
                                      AsymptoticPicFactor(2,'native',1)))], radial_representation=radial)
    xyz = np.array([chart.geometry(q + delta) for delta in [[.1,-.1,.2],[.3,.05,-.3],[0,0,0]]])
    np.testing.assert_allclose(surface.energies(xyz), [surface.energy(x) for x in xyz], atol=2e-14)
