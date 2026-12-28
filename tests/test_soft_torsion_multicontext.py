"""Independent periodic recovery checks for shared soft-dihedral residuals."""
import numpy as np
import pytest
from matrix_architect.torsion_scan import (
    ZaffTorsionScanContext, fit_zaff_multicontext_torsion_fourier,
)


def scans():
    result = []
    for label, count, offset in [('alpha', 24, -400.), ('beta', 37, -399.9)]:
        phase = np.linspace(-np.pi, np.pi, count, endpoint=False)
        baseline = .03 * np.cos(2 * phase) + offset
        correction = .002 * np.cos(phase) - .001 * np.sin(3 * phase)
        result.append(ZaffTorsionScanContext(label, phase, baseline + correction,
                                             baseline, .25 if label == 'beta' else 1.))
    return result


def test_recovers_residual_not_baseline_and_periodicity():
    fitted = fit_zaff_multicontext_torsion_fourier(scans(), coordinate_scale_dq_dphi=1.)
    np.testing.assert_allclose(fitted.correction.cosine_coefficients, [.002, 0., 0.], atol=1e-13)
    np.testing.assert_allclose(fitted.correction.sine_coefficients, [0., 0., -.001], atol=1e-13)
    assert fitted.correction.maximum_residual_hartree < 1e-13
    assert fitted.correction.energy(.37) == pytest.approx(fitted.correction.energy(.37 + 2*np.pi))


def test_independent_energy_zeros_and_sampling_density():
    original = scans()
    repeated = [original[0], ZaffTorsionScanContext('beta',
        np.tile(original[1].phase_offsets_radian, 3),
        np.tile(original[1].qm_energies_hartree, 3) + 1.3,
        np.tile(original[1].baseline_energies_hartree, 3), .25)]
    a = fit_zaff_multicontext_torsion_fourier(original, coordinate_scale_dq_dphi=1.)
    b = fit_zaff_multicontext_torsion_fourier(repeated, coordinate_scale_dq_dphi=1.)
    np.testing.assert_allclose(a.correction.cosine_coefficients, b.correction.cosine_coefficients, atol=1e-13)
    assert b.context_offsets_hartree['beta'] == pytest.approx(1.3)


def test_cutoff_uses_qm_before_baseline_subtraction():
    phase = np.linspace(0., 2*np.pi, 24, endpoint=False)
    qm = .1 * (1 - np.cos(phase))
    fitted = fit_zaff_multicontext_torsion_fourier(
        [ZaffTorsionScanContext('a', phase, qm, qm - .003*np.cos(phase))],
        coordinate_scale_dq_dphi=1., harmonics=(1,),
        maximum_relative_qm_energy_hartree=.11)
    assert fitted.excluded_points['a'] > 0
    assert fitted.correction.cosine_coefficients[0] == pytest.approx(.003)


def test_rejects_unidentifiable_and_duplicate_contexts():
    scan = ZaffTorsionScanContext('x', [0., np.pi], [0., 1.], [0., 0.])
    with pytest.raises(ValueError, match='identify'):
        fit_zaff_multicontext_torsion_fourier([scan], coordinate_scale_dq_dphi=1.)
    with pytest.raises(ValueError, match='uniquely'):
        fit_zaff_multicontext_torsion_fourier([scan, scan], coordinate_scale_dq_dphi=1.)


def test_context_weights_and_analytic_local_derivatives():
    phase = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    contexts = [ZaffTorsionScanContext('a', phase, .002*np.cos(phase), phase*0, 1.),
                ZaffTorsionScanContext('b', np.tile(phase, 3),
                    np.tile(.006*np.cos(phase), 3), np.tile(phase*0, 3), .25)]
    fit = fit_zaff_multicontext_torsion_fourier(contexts,
        coordinate_scale_dq_dphi=2., harmonics=(1,)).correction
    expected = (.002 + .25*.006) / 1.25
    assert fit.cosine_coefficients[0] == pytest.approx(expected)
    assert fit.local_gradient == pytest.approx(0., abs=1e-14)
    assert fit.local_quadratic == pytest.approx(-expected/4)
    assert fit.local_quartic == pytest.approx(expected/16)


def test_staggered_six_point_contexts_identify_third_harmonic():
    contexts=[]
    for label,offset in [('alpha',0),('beta',30)]:
        phase=np.radians(np.arange(offset,360,60,dtype=float))
        target=.002*np.cos(phase)+.003*np.cos(3*phase)-.001*np.sin(3*phase)
        contexts.append(ZaffTorsionScanContext(label,phase,target,phase*0))
    fit=fit_zaff_multicontext_torsion_fourier(contexts,coordinate_scale_dq_dphi=1.)
    np.testing.assert_allclose(fit.correction.cosine_coefficients,[.002,0.,.003],atol=1e-13)
    np.testing.assert_allclose(fit.correction.sine_coefficients,[0.,0.,-.001],atol=1e-13)


def test_four_nodes_and_analytic_torques_identify_three_harmonics():
    phase = np.radians([0., 60., 120., 180.])
    c, s = np.array([.002, -.003, .001]), np.array([-.001, .0004, .0007])
    n = np.arange(1, 4)
    def energy(x): return np.cos(x[:,None]*n) @ c + np.sin(x[:,None]*n) @ s
    derivative = (-np.sin(phase[:,None]*n)*n) @ c + (np.cos(phase[:,None]*n)*n) @ s
    baseline = .03*np.cos(phase)
    fit = fit_zaff_multicontext_torsion_fourier([ZaffTorsionScanContext(
        'sparse', phase, energy(phase)+baseline+2., baseline,
        qm_torques_hartree_per_radian=derivative-.03*np.sin(phase),
        baseline_torques_hartree_per_radian=-.03*np.sin(phase))], coordinate_scale_dq_dphi=1.)
    np.testing.assert_allclose(fit.correction.cosine_coefficients, c, atol=1e-13)
    np.testing.assert_allclose(fit.correction.sine_coefficients, s, atol=1e-13)
    hold = np.radians([270.])
    assert fit.correction.energy(hold[0]) == pytest.approx(energy(hold)[0], abs=1e-13)
    assert fit.context_torque_rmse_hartree_per_radian['sparse'] < 1e-13


def test_rejects_unpaired_or_invalid_torques():
    base = dict(label='bad', phase_offsets_radian=[0.,1.], qm_energies_hartree=[0.,0.],
                baseline_energies_hartree=[0.,0.], qm_torques_hartree_per_radian=[0.,0.])
    with pytest.raises(ValueError, match='together'):
        fit_zaff_multicontext_torsion_fourier([ZaffTorsionScanContext(**base)], coordinate_scale_dq_dphi=1.)
    with pytest.raises(ValueError, match='lengths'):
        fit_zaff_multicontext_torsion_fourier([ZaffTorsionScanContext(**base,
            baseline_torques_hartree_per_radian=[0.])], coordinate_scale_dq_dphi=1.)
