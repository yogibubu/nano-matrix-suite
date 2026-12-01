"""Independent dense references for recycled windows and tensor operator actions."""
import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags
from scipy.special import roots_hermite
from matrix_trinity.vibronic_energy_windows import (
    SpectralWindowCount, QualifiedEigenwindow, PreparedEnergyWindows,
    qualify_operator_eigenpairs, plan_gaussian_energy_windows,
    save_prepared_energy_windows, load_prepared_energy_windows,
)
from matrix_trinity.vibronic_recycled_subspace import embed_recycled_vectors
from matrix_trinity.vibronic_recycled_subspace import load_recycled_guesses
from matrix_trinity.vibronic_inverse_iteration import DenseShiftedInverse,refine_inverse_window
from matrix_trinity.vibronic_inverse_iteration import _orthonormalize_inverse_block
from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator, HarmonicExtensionReference
from matrix_trinity.native_tensor_operator import native_extension_tensor_operator
from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian, sparse_gaussian_spectral_density_batch


def functions(maximum, count):
    x, w = roots_hermite(count)
    p = np.empty((maximum+1, count)); p[0] = np.pi**(-.25)
    if maximum: p[1] = np.sqrt(2)*x*p[0]
    for i in range(2, maximum+1):
        p[i] = np.sqrt(2/i)*x*p[i-1]-np.sqrt((i-1)/i)*p[i-2]
    return x, p*np.sqrt(w)


@pytest.mark.parametrize('complex_packets', [False, True])
def test_tensor_action_matches_all_dense_couplings(complex_packets):
    axes, fs = zip(functions(3, 7), functions(2, 6))
    # Unsorted, incomplete tensor basis; every retained coupling still counted.
    basis = np.array([[2, 1], [0, 0], [3, 0], [1, 2], [0, 1]])
    x, y = np.meshgrid(*axes, indexing='ij')
    residual = .07*x**3+.02*x*x*y+.03*np.cos(y)+.002*x**4
    reference = diags(np.arange(5.)+1.)
    op = NativeTensorQuadratureOperator(basis, fs, residual, reference=reference,
                                       maximum_batch_size=2)
    phi = np.array([fs[0][a, :, None]*fs[1][b, None, :] for a, b in basis]).reshape(5, -1)
    dense = reference.toarray()+(phi*residual.ravel())@phi.T
    rng = np.random.default_rng(81); packets = rng.normal(size=(5, 7))
    if complex_packets: packets = packets+1j*rng.normal(size=packets.shape)
    np.testing.assert_allclose(op@packets, dense@packets, atol=2e-13, rtol=1e-13)
    np.testing.assert_allclose(op@packets[:, 0], dense@packets[:, 0], atol=2e-13)
    assert op.diagnostics['numerical_couplings_pruned'] is False
    with pytest.raises(MemoryError):
        NativeTensorQuadratureOperator(basis, fs, residual, reference=reference,
            maximum_workspace_bytes=1)@packets


def test_harmonic_extension_uses_actual_parent_submatrices():
    parent = np.array([[2., .1, .3], [.1, 3., .2], [.3, .2, 5.]])
    blocks = [(0, 3, 0, np.arange(3)), (3, 5, 1, np.array([0, 2]))]
    op = HarmonicExtensionReference(parent, blocks, 7., 5)
    expected = np.zeros((5, 5)); expected[:3, :3] = parent+3.5*np.eye(3)
    expected[3:, 3:] = parent[np.ix_([0, 2], [0, 2])]+10.5*np.eye(2)
    np.testing.assert_allclose(op@np.eye(5), expected)


def test_extension_factory_preserves_frozen_parent_and_original_residual():
    parent = np.diag([20., 80., 140.])+.2*np.ones((3, 3))
    core = SparseVibrationalHamiltonian(np.arange(3)[:, None], np.array([60.]),
        csr_matrix(parent), dict(quadrature_points_per_axis=7))
    basis = np.array([[i, j] for j in range(3) for i in range(3)])
    x, f = functions(2, 7); residual = .02*x[:, None]*x[None, :]+.03*x[None, :]**4
    op = native_extension_tensor_operator(core, basis, extra_frequency_cm=70.,
        quadrature_points_per_axis=[7, 7], residual_cm=residual)
    ref = np.zeros((9, 9))
    for j in range(3): ref[j*3:(j+1)*3, j*3:(j+1)*3] = parent+(j+.5)*70.*np.eye(3)
    phi = np.array([f[i, :, None]*f[j, None, :] for i, j in basis]).reshape(9, -1)
    np.testing.assert_allclose(op@np.eye(9), ref+(phi*residual.ravel())@phi.T, atol=2e-12)


def test_recycled_basis_embedding_preserves_occupations():
    source = np.array([[1, 0], [0, 0]])
    target = np.array([[0, 0], [0, 1], [1, 0]])
    np.testing.assert_array_equal(embed_recycled_vectors(source, target, np.eye(2)),
                                  [[0, 1], [0, 0], [1, 0]])
    with pytest.raises(ValueError, match='contain'):
        embed_recycled_vectors(source, target[:1], np.eye(2))


def test_recycled_guesses_need_no_source_matrix(tmp_path):
    from matrix_trinity.vibronic_spectral_cache import PreparedGaussianSpectrum,save_gaussian_spectrum
    np.savez(tmp_path/'basis.npz',basis=np.arange(3)[:,None],frequencies_cm=np.array([10.]))
    spectrum=PreparedGaussianSpectrum(np.array([1.,2.]),np.eye(3)[:,:2],20.,'source',{})
    save_gaussian_spectrum(spectrum,tmp_path/'spectrum')
    guesses=load_recycled_guesses(tmp_path/'basis.npz',tmp_path/'spectrum')
    np.testing.assert_array_equal(guesses.eigenvectors,spectrum.eigenvectors)
    assert guesses.source_hamiltonian_sha256=='source' and len(guesses.basis_archive_sha256)==64
    assert not guesses.basis.flags.writeable


def test_inverse_window_reuses_one_factor_and_qualifies_all_counted_levels():
    rng=np.random.default_rng(251);n=24;raw=rng.normal(size=(n,n))
    matrix=np.diag(np.arange(n)*10.)+.02*(raw+raw.T);e,u=eigh(matrix)
    count=SpectralWindowCount('exact',55.,95.,6,10,'independent dense count')
    initial=u[:,3:13]+.02*rng.normal(size=(n,10))
    factor=DenseShiftedInverse(matrix,75.,hamiltonian_sha256='exact')
    result=refine_inverse_window(matrix,initial,count=count,shifted_inverse=factor,
        hamiltonian_sha256='exact',residual_tolerance_cm=1e-9)
    np.testing.assert_allclose(result.energies_cm,e[6:10],atol=1e-9)
    assert result.diagnostics['maximum_residual_cm']<1e-9
    with pytest.raises(MemoryError):
        DenseShiftedInverse(matrix,75.,hamiltonian_sha256='exact',maximum_workspace_bytes=1)


@pytest.mark.parametrize('complex_case',[False,True])
def test_checked_inverse_block_orthogonalization(complex_case):
    rng=np.random.default_rng(171);values=rng.normal(size=(80,8))
    if complex_case:values=values+1j*rng.normal(size=values.shape)
    rotation=np.linalg.qr(rng.normal(size=(8,8)))[0]
    values=(values*np.logspace(0,-5,8))@rotation
    q,method=_orthonormalize_inverse_block(values)
    np.testing.assert_allclose(q.conj().T@q,np.eye(8),atol=5e-13)
    assert np.linalg.norm(values-q@(q.conj().T@values))/np.linalg.norm(values)<1e-12
    assert method in ('checked CholeskyQR2','Householder fallback')


def prepared_case():
    matrix = np.diag(np.arange(80.)*10.)
    h = SparseVibrationalHamiltonian(np.arange(80)[:, None], np.array([10.]), csr_matrix(matrix), {})
    e, u = eigh(matrix); windows = []
    for lo, hi in [(55., 245.), (455., 645.)]:
        use = (e > lo)&(e < hi)
        count = SpectralWindowCount(h.fingerprint, lo, hi, int((e < lo).sum()),
            int((e < hi).sum()), 'independent dense eigenvalue count')
        checks = qualify_operator_eigenpairs(matrix, e[use], u[:, use])
        windows.append(QualifiedEigenwindow(e[use], u[:, use], count, checks))
    prepared = PreparedEnergyWindows(windows, operator=matrix, hamiltonian_sha256=h.fingerprint)
    return h, matrix, e, u, prepared


def test_energy_window_bounds_include_both_edges_and_internal_gap():
    h, matrix, e, u, prepared = prepared_case()
    rng = np.random.default_rng(41); packets = rng.normal(size=(80, 4))
    targets = np.array([150., 550., 350., 54.])
    out = prepared.evaluate(packets, targets, sigma_cm=5., tolerance_per_strength=1e-10)
    full = np.sum(abs(u.T@packets)**2*np.exp(-.5*((e[:, None]-targets)/5.)**2), axis=0)/(np.sqrt(2*np.pi)*5.)
    assert np.all(abs(out['densities_per_cm']-full) <= out['absolute_error_bounds_per_cm']+1e-14)
    np.testing.assert_array_equal(out['accepted'], [True, True, False, False])
    batch = sparse_gaussian_spectral_density_batch(h, packets[:, :2], targets[:2],
        gaussian_sigma_cm=5., density_tolerance_per_strength=1e-10, prepared_spectrum=prepared)
    np.testing.assert_allclose(batch['densities_per_cm'], full[:2], atol=1e-12)


def test_window_storage_checksums_and_cpu_requalification(tmp_path):
    h, matrix, _, _, prepared = prepared_case(); path = tmp_path/'windows'
    save_prepared_energy_windows(prepared, path)
    loaded = load_prepared_energy_windows(path, operator=matrix, hamiltonian_sha256=h.fingerprint)
    np.testing.assert_array_equal(loaded.energies_cm, prepared.energies_cm)
    with (path/'vectors-0000.npy').open('ab') as stream: stream.write(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        load_prepared_energy_windows(path, operator=matrix, hamiltonian_sha256=h.fingerprint)


def test_window_rejects_missing_levels_and_invalid_boundary():
    count = SpectralWindowCount('one', 0., 3., 0, 2, 'independent')
    checks = dict(maximum_residual_cm=0., maximum_orthogonality_error=0.)
    with pytest.raises(ValueError, match='counted'):
        QualifiedEigenwindow(np.array([1.]), np.eye(3)[:, :1], count, checks)
    with pytest.raises(ValueError):
        SpectralWindowCount('one', 0., 3., 3, 2, 'independent')


def test_gaussian_window_planning_merges_overlaps_only():
    intervals = plan_gaussian_energy_windows([10., 11., 100.], sigma_cm=1., tolerance_per_strength=1e-10)
    assert len(intervals) == 2 and intervals[0][1] < intervals[1][0]


def test_reject_unqualified_or_approximate_eigenpairs():
    with pytest.raises(ArithmeticError, match='qualification'):
        qualify_operator_eigenpairs(np.diag([1., 2.]), [1.], np.array([[0.], [1.]]))
    from scipy.sparse.linalg import aslinearoperator
    op = aslinearoperator(np.diag([1., 2., 3.])); op.approximate_products = True
    witness = SpectralWindowCount('one', .4, 1.4, 0, 1, 'independent')
    factor=DenseShiftedInverse(np.diag([1.,2.,3.]),.5*(.4+1.4),hamiltonian_sha256='one')
    with pytest.raises(ValueError, match='CPU qualification'):
        refine_inverse_window(op, np.eye(3)[:, :1], count=witness,
            hamiltonian_sha256='one', shifted_inverse=factor)
