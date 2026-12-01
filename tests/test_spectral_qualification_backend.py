"""Equivalent bounded-memory qualification paths and streaming cache identity."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

from matrix_trinity.vibronic_spectral_cache import (
    PreparedGaussianSpectrum, _file_sha256, _qualify,
    load_gaussian_spectrum, save_gaussian_spectrum,
)


@pytest.mark.parametrize('complex_case', [False, True])
def test_dense_and_sparse_residuals_check_same_eigenpairs(complex_case):
    rng = np.random.default_rng(817)
    raw = rng.normal(size=(96, 96))
    if complex_case:
        raw = raw+1j*rng.normal(size=raw.shape)
    vectors = np.linalg.qr(raw)[0]
    energies = np.arange(96.)
    matrix = (vectors*energies)@vectors.conj().T
    h = SimpleNamespace(matrix_cm=csr_matrix(matrix))
    dense = _qualify(h, energies, vectors, workers=1)
    sparse = _qualify(h, energies, vectors, workers=1, maximum_workspace_bytes=1)
    assert dense['residual_product_backend'] == 'dense BLAS'
    assert sparse['residual_product_backend'] == 'sparse CSR'
    for result in (dense, sparse):
        assert result['maximum_residual_cm'] < 1e-10
        assert result['maximum_orthogonality_error'] < 1e-12
    bad = energies.copy(); bad[65] += .01
    for budget in (1, 64*1024**3):
        with pytest.raises(ArithmeticError):
            _qualify(h, bad, vectors, workers=1, maximum_workspace_bytes=budget)


def test_sparse_operator_keeps_sparse_backend():
    h = SimpleNamespace(matrix_cm=diags(np.arange(96.), format='csr'))
    result = _qualify(h, np.arange(96.), np.eye(96), workers=1)
    assert result['residual_product_backend'] == 'sparse CSR'


def test_streaming_hash_matches_full_bytes_across_chunk_boundary(tmp_path):
    payload = b'abcd'*(2*1024**2+17)
    path = tmp_path/'array.bin'; path.write_bytes(payload)
    assert _file_sha256(path) == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize('filename', ['energies_cm.npy', 'eigenvectors.npy'])
def test_streaming_cache_roundtrip_and_corruption(tmp_path, filename):
    spectrum = PreparedGaussianSpectrum(np.arange(4.), np.eye(4), None, 'identity', {})
    directory = tmp_path/'spectrum'
    save_gaussian_spectrum(spectrum, directory)
    loaded = load_gaussian_spectrum(directory)
    np.testing.assert_array_equal(loaded.eigenvectors, spectrum.eigenvectors)
    assert not loaded.eigenvectors.flags.writeable
    with (directory/filename).open('r+b') as stream:
        stream.seek(-1, 2); value = stream.read(1)
        stream.seek(-1, 2); stream.write(bytes([value[0]^1]))
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_gaussian_spectrum(directory)
