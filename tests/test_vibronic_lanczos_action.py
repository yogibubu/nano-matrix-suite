"""Qualify the existing Gauss-Lanczos filter with Hamiltonian actions."""
import json
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import aslinearoperator
from scipy.special import roots_hermite
from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
from matrix_trinity.quantum_dynamics import QuantumDynamics
from matrix_trinity.vibronic_sparse import lanczos_gaussian_spectral_density


@pytest.mark.parametrize('complex_packet', [False, True])
@pytest.mark.parametrize('complex_hamiltonian', [False, True])
def test_action_filter_matches_independent_eigensystem(complex_packet, complex_hamiltonian):
    rng = np.random.default_rng(701)
    raw = rng.normal(size=(32, 32))
    if complex_hamiltonian:
        raw = raw+1j*rng.normal(size=(32, 32))
    h = (raw+raw.conj().T)*.1+np.diag(np.arange(32.))
    energies, vectors = np.linalg.eigh(h)
    packet = rng.normal(size=32)
    if complex_packet:
        packet = packet+1j*rng.normal(size=32)
    dynamics = QuantumDynamics(aslinearoperator(h), energy_bounds_cm=(-5., 40.),
                               coordinate_id='test')
    options = dict(gaussian_sigma_cm=3., minimum_steps=16, maximum_steps=256)
    result = lanczos_gaussian_spectral_density(dynamics, packet, 14., **options)
    reference = np.sum(abs(vectors.conj().T@packet)**2*np.exp(-.5*((energies-14.)/3.)**2))/(np.sqrt(2*np.pi)*3.)
    np.testing.assert_allclose(result['density_per_cm'], reference, rtol=1e-10)
    sparse = lanczos_gaussian_spectral_density(csr_matrix(h), packet, 14., **options)
    np.testing.assert_allclose(result['density_per_cm'], sparse['density_per_cm'], rtol=1e-10)
    assert result['diagnostics']['hamiltonian_action_only']
    assert not result['diagnostics']['error_estimate_is_bound']
    assert not result['diagnostics']['final_eigenvectors_computed']
    json.dumps(result, allow_nan=False)
    history = result['diagnostics']['checkpoints']
    resolution = result['diagnostics']['minimum_resolution_steps']
    for previous, current in zip(history, history[1:]):
        if previous['steps'] >= resolution:
            assert current['steps'] == min(256, previous['steps']+max(16, (resolution+1)//2))


def test_action_work_guard_and_zero_packet():
    dynamics = QuantumDynamics(aslinearoperator(np.diag([1., 2.])),
                               energy_bounds_cm=(1., 2.), coordinate_id='test')
    with pytest.raises(MemoryError, match='work budget'):
        lanczos_gaussian_spectral_density(dynamics, np.ones(2), 1.,
            gaussian_sigma_cm=.1, maximum_matvec_work=3)
    result = lanczos_gaussian_spectral_density(dynamics, np.zeros(2), 1., gaussian_sigma_cm=.1)
    assert result['density_per_cm'] == 0.
    assert result['diagnostics']['matvec_count'] == 0


def test_action_returns_no_density_when_unresolved():
    dynamics = QuantumDynamics(aslinearoperator(np.diag(np.arange(10.))),
                               energy_bounds_cm=(0., 9.), coordinate_id='test')
    with pytest.raises(RuntimeError, match='no density inferred'):
        lanczos_gaussian_spectral_density(dynamics, np.ones(10), 4.,
            gaussian_sigma_cm=.1, minimum_steps=1, maximum_steps=1)


def test_native_tensor_filter_preserves_all_quadrature_couplings():
    x, weights = roots_hermite(8)
    functions = np.empty((4, len(x)))
    functions[0] = np.pi**(-.25)
    functions[1] = np.sqrt(2)*x*functions[0]
    for order in range(2, 4):
        functions[order] = (np.sqrt(2/order)*x*functions[order-1]
            -np.sqrt((order-1)/order)*functions[order-2])
    functions *= np.sqrt(weights)
    basis = np.array([(i, j) for i in range(4) for j in range(4)])
    harmonic = (basis+.5)@np.array([3., 5.])
    residual = .1*x[:, None]**4+.05*x[:, None]*x[None, :]
    operator = NativeTensorQuadratureOperator(basis, [functions, functions], residual,
                                             reference=diags(harmonic))
    phi = np.array([functions[i, :, None]*functions[j, None, :] for i, j in basis]).reshape(16, -1)
    dense = np.diag(harmonic)+(phi*residual.ravel())@phi.T
    energies, vectors = np.linalg.eigh(dense)
    assert energies.min() > -5. and energies.max() < 100.
    packet = np.random.default_rng(37).normal(size=16)
    dynamics = QuantumDynamics(operator, energy_bounds_cm=(-5., 100.), coordinate_id='native')
    result = lanczos_gaussian_spectral_density(dynamics, packet, 15.,
        gaussian_sigma_cm=3., minimum_steps=16, maximum_steps=128)
    expected = np.sum(abs(vectors.T@packet)**2*np.exp(-.5*((energies-15.)/3.)**2))/(3*np.sqrt(2*np.pi))
    np.testing.assert_allclose(result['density_per_cm'], expected, rtol=1e-10)
