"""Equivalent dense drivers and loop layouts preserve the finite rate model."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from matrix_trinity.vibronic_rates import (
    _accumulate_coherent_serial, _accumulate_coherent_parallel,
)
from matrix_trinity.vibronic_spectral_cache import acquire_gaussian_spectrum


@pytest.mark.parametrize('complex_case', [False, True])
def test_dense_drivers_preserve_window_contractions(complex_case):
    rng = np.random.default_rng(734)
    raw = rng.normal(size=(40, 40))
    if complex_case:
        raw = raw+1j*rng.normal(size=raw.shape)
    q = np.linalg.qr(raw)[0]
    h = SimpleNamespace(matrix_cm=csr_matrix((q*np.arange(40.))@q.conj().T),
                        basis=np.arange(40)[:, None], frequencies_cm=np.array([1.]))
    args = dict(target_max_cm=8., gaussian_sigma_cm=2., tolerance_per_strength=1e-8)
    spectra = [acquire_gaussian_spectrum(h, dense_driver=d, **args) for d in ('evr', 'evd')]
    np.testing.assert_allclose(spectra[0].energies_cm, spectra[1].energies_cm, atol=5e-13)
    assert spectra[0].omitted_lower_bound_cm == spectra[1].omitted_lower_bound_cm
    packets = rng.normal(size=(40, 3))+1j*rng.normal(size=(40, 3))
    values = [s.evaluate(packets, np.array([0., 4., 8.]), sigma_cm=2.,
                        tolerance_per_strength=1e-8) for s in spectra]
    np.testing.assert_allclose(values[0]['densities_per_cm'], values[1]['densities_per_cm'],
                               rtol=2e-13, atol=2e-13)
    np.testing.assert_array_equal(values[0]['accepted'], values[1]['accepted'])
    np.testing.assert_allclose(values[0]['absolute_error_bounds_per_cm'],
                               values[1]['absolute_error_bounds_per_cm'])
    assert 'evd' in spectra[1].diagnostics['solver']


def test_dense_driver_rejects_inapplicable_backend():
    h = SimpleNamespace(matrix_cm=csr_matrix(np.eye(2)))
    with pytest.raises(ValueError, match='dense_driver'):
        acquire_gaussian_spectrum(h, target_max_cm=0., gaussian_sigma_cm=1.,
                                  method='mkl-dense', dense_driver='evd')


@pytest.mark.parametrize('nodes', [1, 4, 16, 64])
def test_coherent_loop_layouts_preserve_all_three_filters(nodes):
    rng = np.random.default_rng(391+nodes)
    # Match the noncontiguous time-major view returned by evaluate_grid.
    packets = (rng.normal(size=(35, 17, nodes))
               +1j*rng.normal(size=(35, 17, nodes))).transpose(1, 0, 2)
    phase = np.exp(1j*rng.normal(size=(17, 35)))
    carrier = np.exp(1j*rng.normal(size=17))
    rules = rng.normal(size=(3, 17))
    expected = np.einsum('rt,tl,t,tln->rln', rules, phase, carrier, packets)
    for fn in (_accumulate_coherent_serial, _accumulate_coherent_parallel):
        np.testing.assert_allclose(fn(phase, packets, carrier, rules), expected,
                                   rtol=3e-13, atol=3e-13)
