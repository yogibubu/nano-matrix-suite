import numpy as np
import pytest
from scipy.linalg import eigh
from matrix_trinity.vibronic_energy_windows import acquire_dense_eigenwindow


@pytest.mark.parametrize('complex_case', [False, True])
def test_dense_window_has_independent_complete_count_and_residual(complex_case):
    rng = np.random.default_rng(821)
    x = rng.normal(size=(24, 24))
    if complex_case: x = x+1j*rng.normal(size=x.shape)
    a = np.diag(np.arange(24)*10.)+.03*(x+x.conj().T)
    e, u = eigh(a)
    result = acquire_dense_eigenwindow(a, 55., 95., hamiltonian_sha256='fixed')
    np.testing.assert_allclose(result.energies_cm, e[6:10], atol=1e-10)
    assert result.count.below_lower == 6 and result.count.below_upper == 10
    assert result.diagnostics['independently_counted_levels'] == 4
    assert result.diagnostics['maximum_residual_cm'] < 1e-10
    assert not result.eigenvectors.flags.writeable
    with pytest.raises(MemoryError):
        acquire_dense_eigenwindow(a, 55., 95., hamiltonian_sha256='fixed', maximum_workspace_bytes=1)


def test_dense_window_refuses_empty_or_unresolved_boundaries():
    a = np.diag([1., 3., 6.])
    with pytest.raises(ValueError, match='empty'):
        acquire_dense_eigenwindow(a, 7., 8., hamiltonian_sha256='fixed')
    with pytest.raises(ArithmeticError, match='boundary'):
        acquire_dense_eigenwindow(a, 3., 7., hamiltonian_sha256='fixed')
