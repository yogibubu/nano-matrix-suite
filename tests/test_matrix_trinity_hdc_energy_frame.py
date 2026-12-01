import numpy as np
import pytest
from scipy.linalg import eigh, expm

from matrix_trinity import assess_hdc_energy_frame, refine_hdc_wavefunctions


def test_doublet_deformation_and_residual_identity():
    h = np.array([[0., 40j], [-40j, 100.]])
    theta, u = eigh(h)
    prescribed = np.array([0., 80.])
    report = assess_hdc_energy_frame(h, u, prescribed)
    np.testing.assert_allclose(report['residual_identity_rhs_cm'],
                               report['prescribed_energy_residual_norms_cm'], atol=1e-12)
    ratio = 80 / np.diff(theta)[0]
    np.testing.assert_allclose(report['pair_gap_ratios'][0, 1], ratio)
    effective = (u * prescribed) @ u.conj().T
    np.testing.assert_allclose(effective[0, 1], ratio * h[0, 1], atol=1e-12)
    assert max(report['mechanical_residual_norms_cm']) < 1e-12


def test_partial_frame_reference_shifts_and_phases():
    rng = np.random.default_rng(341)
    a = rng.normal(size=(5, 5)) + 1j*rng.normal(size=(5, 5))
    h = a + a.conj().T
    theta, u = eigh(h)
    u = u[:, :3]
    e = theta[:3] + [0., .2, -.1]
    original = assess_hdc_energy_frame(h, u, e)
    shifted = assess_hdc_energy_frame(h + 17*np.eye(5),
                                     u*np.exp(1j*np.array([.2, .8, -.7])), e+17)
    for key in ['excitation_corrections_cm', 'pair_gap_changes_cm', 'pair_gap_ratios',
                'centered_projected_deformation_frobenius_cm']:
        np.testing.assert_allclose(original[key], shifted[key], atol=1e-12)
    assert original['partial_frame']


def test_degenerate_gap_mask_and_invalid_frame():
    report = assess_hdc_energy_frame(np.eye(2), np.eye(2), [1., 2.])
    assert not report['pair_gap_ratio_defined'].any()
    assert np.isfinite(report['pair_gap_ratios']).all()
    with pytest.raises(ValueError):
        assess_hdc_energy_frame(np.eye(2), 2*np.eye(2), [1., 2.])
    with pytest.raises(ValueError):
        assess_hdc_energy_frame([[1., 2.], [0., 1.]], np.eye(2), [1., 2.])


def test_collective_refinement_with_ill_conditioned_residual_directions():
    rng = np.random.default_rng(128)
    n, k = 48, 18
    coupling = rng.normal(size=(n, n))
    coupling *= np.geomspace(1e-12, 1, n)[None, :]
    initial = expm((coupling-coupling.T)*.1)[:, :k]
    h = np.diag(np.linspace(1000., 9000., n))
    prescribed = np.linspace(0., 8000., k)
    result = refine_hdc_wavefunctions(h, initial, prescribed,
                                    maximum_subspace=n, maximum_iterations=12)
    assert result['converged']
    assert max(result['residual_norms_cm']) < 1e-5
    np.testing.assert_allclose(result['vectors'].conj().T @ result['vectors'],
                               np.eye(k), atol=1e-11)
    np.testing.assert_array_equal(result['energies_cm'], prescribed)
