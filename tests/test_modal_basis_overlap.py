import numpy as np
from scipy.fft import dst
from matrix_dvr.modal_overlap import sine_dvr_modal_overlap, harmonic_sine_dvr_modal_overlap


def test_exact_sine_overlap_between_different_boxes_and_grids():
    rng = np.random.default_rng(8195)
    ci = np.linalg.qr(rng.normal(size=(7, 3)))[0]; cf = np.linalg.qr(rng.normal(size=(11, 4)))[0]
    ui = dst(ci, type=1, norm='ortho', axis=0); uf = dst(cf, type=1, norm='ortho', axis=0)
    np.testing.assert_allclose(sine_dvr_modal_overlap(ui, uf, initial_width=12., final_width=12.),
                               cf[:7].T@ci, atol=1e-13)
    x, w = np.polynomial.legendre.leggauss(256); x *= 6.; w *= 6.
    fi = np.sin((x[:, None]+6)*np.arange(1,8)*np.pi/12)*np.sqrt(2/12)@ci
    ff = np.sin((x[:, None]+10)*np.arange(1,12)*np.pi/20)*np.sqrt(2/20)@cf
    exact = ff.T@(w[:, None]*fi)
    np.testing.assert_allclose(sine_dvr_modal_overlap(ui, uf, initial_width=12., final_width=20.), exact, atol=1e-13)


def test_harmonic_sine_overlap_has_correct_parity_phase_and_quadrature_limit():
    c = np.zeros((31, 1)); c[0] = 1.
    u = dst(c, type=1, norm='ortho', axis=0)
    a = harmonic_sine_dvr_modal_overlap(u, width=12., maximum_degree=40, quadrature_count=256)
    b = harmonic_sine_dvr_modal_overlap(u, width=12., maximum_degree=40, quadrature_count=384)
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(a[1::2], 0., atol=1e-13)
    assert np.sum(abs(a)**2) <= 1+1e-12
    np.testing.assert_allclose(harmonic_sine_dvr_modal_overlap(1j*u, width=12., maximum_degree=40), 1j*a, atol=1e-13)
