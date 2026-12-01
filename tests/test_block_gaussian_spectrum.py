"""Exact disjoint-support spectra: contractions, guards and portable storage."""
from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix, block_diag, eye

from matrix_trinity.vibronic_spectral_cache import (
    PreparedGaussianSpectrum, PreparedBlockGaussianSpectrum,
    load_gaussian_spectrum, save_gaussian_spectrum,
)
from matrix_trinity.vibronic_sparse import (
    SparseVibrationalHamiltonian, sparse_gaussian_spectral_density_batch,
)
from matrix_trinity.native_pes_extension import acquire_harmonic_extension_spectrum


def _case(complex_case=False, partial=False):
    rng = np.random.default_rng(927)
    parts = []
    for index in range(2):
        raw = rng.normal(size=(4, 4))
        if complex_case:
            raw = raw+1j*rng.normal(size=raw.shape)
        vectors = np.linalg.qr(raw)[0]
        levels = np.array([1., 3., 5., 7.])+index
        if partial:
            levels = levels[:2]; vectors = vectors[:, :2]
        local = PreparedGaussianSpectrum(levels, vectors, 10. if partial else None,
                                         'local'+str(index), {})
        parts.append((np.arange(index, 8, 2), local))
    return PreparedBlockGaussianSpectrum(8, tuple(parts), 10. if partial else None, 'whole', {})


@pytest.mark.parametrize('complex_case', [False, True])
@pytest.mark.parametrize('partial', [False, True])
def test_block_contractions_match_dense_and_tail_contract(complex_case, partial):
    blocked = _case(complex_case, partial)
    dense = blocked.to_dense()
    rng = np.random.default_rng(824)
    packets = rng.normal(size=(8, 6))+1j*rng.normal(size=(8, 6))
    targets = np.array([-4., -2., 0., 4., 8., 14.])
    options = dict(sigma_cm=.7, tolerance_per_strength=1e-10)
    actual = blocked.evaluate(packets, targets, **options)
    expected = dense.evaluate(packets, targets, **options)
    np.testing.assert_allclose(actual['densities_per_cm'], expected['densities_per_cm'], rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(actual['absolute_error_bounds_per_cm'], expected['absolute_error_bounds_per_cm'])
    np.testing.assert_array_equal(actual['accepted'], expected['accepted'])
    assert actual['diagnostics']['projected_level_count'] == expected['diagnostics']['projected_level_count']
    assert not hasattr(blocked, 'eigenvectors')
    with pytest.raises(MemoryError):
        blocked.to_dense(maximum_workspace_bytes=1)


def test_full_norm_bound_includes_rows_without_retained_eigenvectors():
    local = PreparedGaussianSpectrum(np.array([1.]), np.eye(2)[:, :1], 10., 'local', {})
    blocked = PreparedBlockGaussianSpectrum(4, ((np.array([0, 1]), local),), 10., 'whole', {})
    packets = np.array([[0.], [0.], [3.], [4.]])
    options = dict(sigma_cm=.5, tolerance_per_strength=1e-10)
    actual = blocked.evaluate(packets, np.array([0.]), **options)
    dense = blocked.to_dense().evaluate(packets, np.array([0.]), **options)
    np.testing.assert_array_equal(actual['absolute_error_bounds_per_cm'], dense['absolute_error_bounds_per_cm'])
    assert actual['absolute_error_bounds_per_cm'][0] >= 25*.5e-10
    assert actual['densities_per_cm'][0] == 0.


def test_block_validation_rejects_overlap_and_uncovered_or_unbounded_rows():
    good = _case()
    rows, local = good.parts[0]
    for parts, bound in [(((rows, local), (rows, local)), None),
                         (((rows, local),), None),
                         (good.parts, 2.)]:
        with pytest.raises(ValueError):
            PreparedBlockGaussianSpectrum(8, parts, bound, 'whole', {})
    partial = _case(partial=True)
    with pytest.raises(ValueError):
        replace(partial, omitted_lower_bound_cm=11.)


@pytest.mark.parametrize('filename', ['rows-0000.npy', 'block-0001/eigenvectors.npy'])
def test_block_storage_roundtrip_and_corruption(tmp_path, filename):
    original = _case(complex_case=True)
    directory = tmp_path/'spectrum'; save_gaussian_spectrum(original, directory)
    assert not (directory/'eigenvectors.npy').exists()
    loaded = load_gaussian_spectrum(directory)
    assert isinstance(loaded, PreparedBlockGaussianSpectrum)
    np.testing.assert_array_equal(loaded.to_dense().eigenvectors, original.to_dense().eigenvectors)
    assert all(not rows.flags.writeable and not local.eigenvectors.flags.writeable
               for rows, local in loaded.parts)
    with (directory/filename).open('r+b') as stream:
        stream.seek(-1, 2); last = stream.read(1)
        stream.seek(-1, 2); stream.write(bytes([last[0]^1]))
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_gaussian_spectrum(directory)


def test_block_storage_rejects_path_traversal(tmp_path):
    directory = tmp_path/'spectrum'; save_gaussian_spectrum(_case(), directory)
    path = directory/'metadata.json'; metadata = json.loads(path.read_text())
    metadata['blocks'][0]['directory'] = '../other'
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='filenames'):
        load_gaussian_spectrum(directory)


def test_block_spectrum_integrates_with_bounded_sparse_filter():
    blocked = _case(complex_case=True)
    dense = blocked.to_dense()
    matrix = (dense.eigenvectors*dense.energies_cm)@dense.eigenvectors.conj().T
    h = SparseVibrationalHamiltonian(np.arange(8)[:, None], np.array([900.]), csr_matrix(matrix), {})
    blocked = replace(blocked, hamiltonian_sha256=h.fingerprint)
    packets = np.arange(16.).reshape(8, 2)+.3j
    options = dict(gaussian_sigma_cm=.7, density_tolerance_per_strength=1e-10)
    actual = sparse_gaussian_spectral_density_batch(h, packets, np.array([3., 6.]),
                                                     prepared_spectrum=blocked, **options)
    expected = dense.evaluate(packets, np.array([3., 6.]), sigma_cm=.7, tolerance_per_strength=1e-10)
    np.testing.assert_allclose(actual['densities_per_cm'], expected['densities_per_cm'], rtol=1e-12)
    with pytest.raises(ValueError, match='does not match'):
        sparse_gaussian_spectral_density_batch(h, packets, np.array([3., 6.]),
            prepared_spectrum=replace(blocked, hamiltonian_sha256='wrong'), **options)


def test_harmonic_extension_reuses_already_blocked_parent_without_padding():
    source = _case(complex_case=True); dense = source.to_dense()
    matrix = csr_matrix((dense.eigenvectors*dense.energies_cm)@dense.eigenvectors.conj().T)
    parent = SparseVibrationalHamiltonian(np.arange(8)[:, None], np.array([900.]), matrix, {})
    source = replace(source, hamiltonian_sha256=parent.fingerprint)
    basis = np.vstack([np.column_stack([parent.basis, np.full(8, n)]) for n in (0, 1)])
    extended = SparseVibrationalHamiltonian(basis, np.array([900., 500.]),
        block_diag([matrix+250*eye(8), matrix+750*eye(8)], format='csr'),
        dict(extra_mode_model='harmonic', parent_sha256=parent.fingerprint))
    result = acquire_harmonic_extension_spectrum(extended, target_max_cm=800.,
        gaussian_sigma_cm=.7, parent=parent, parent_spectrum=source)
    assert isinstance(result, PreparedBlockGaussianSpectrum)
    assert len(result.parts) == 4
    assert np.shares_memory(result.parts[0][1].eigenvectors, source.parts[0][1].eigenvectors)
    full = result.to_dense()
    np.testing.assert_allclose(full.energies_cm, np.linalg.eigvalsh(extended.matrix_cm.toarray()), atol=1e-10)
    np.testing.assert_allclose(extended.matrix_cm@full.eigenvectors,
                               full.eigenvectors*full.energies_cm, atol=1e-10)
