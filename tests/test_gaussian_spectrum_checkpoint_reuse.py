"""Checkpoint reuse retains matrix identity, tail bounds and qualification."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_trinity.vibronic_spectral_cache import (
    PreparedGaussianSpectrum, PreparedBlockGaussianSpectrum,
    load_compatible_gaussian_spectrum, save_gaussian_spectrum,
)


def spectrum():
    return PreparedGaussianSpectrum(np.array([1., 2.]), np.eye(3)[:, :2], 20.,
        'matrix', dict(maximum_residual_cm=1e-12, maximum_orthogonality_error=1e-15))


@pytest.mark.parametrize('blocked', [False, True])
def test_reuse_checked_arrays_and_window(tmp_path, blocked):
    value = spectrum()
    if blocked:
        value = PreparedBlockGaussianSpectrum(3, ((np.arange(3), value),),
                                              20., 'matrix', {})
    path = tmp_path/'checkpoint'
    options = dict(target_max_cm=3., gaussian_sigma_cm=1., tolerance_per_strength=1e-12)
    h = SimpleNamespace(fingerprint='matrix')
    assert load_compatible_gaussian_spectrum(path, h, **options) is None
    save_gaussian_spectrum(value, path)
    loaded = load_compatible_gaussian_spectrum(path, h, **options)
    np.testing.assert_array_equal(loaded.energies_cm, value.energies_cm)
    with pytest.raises(ValueError, match='another Hamiltonian'):
        load_compatible_gaussian_spectrum(path, SimpleNamespace(fingerprint='other'), **options)
    with pytest.raises(ValueError, match='Gaussian window'):
        load_compatible_gaussian_spectrum(path, h, **dict(options, target_max_cm=19.))
    energy_file = path/('block-0000/energies_cm.npy' if blocked else 'energies_cm.npy')
    with energy_file.open('ab') as stream: stream.write(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        load_compatible_gaussian_spectrum(path, h, **options)


def test_reject_unqualified_saved_spectrum(tmp_path):
    path = tmp_path/'checkpoint'
    save_gaussian_spectrum(replace(spectrum(), diagnostics={}), path)
    with pytest.raises(ValueError, match='qualification'):
        load_compatible_gaussian_spectrum(path, SimpleNamespace(fingerprint='matrix'),
            target_max_cm=3., gaussian_sigma_cm=1.)
