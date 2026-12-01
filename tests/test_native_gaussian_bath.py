"""Independent explicit-bath checks of the coupled analytic/native bridge."""
import itertools
import numpy as np
import pytest
from scipy.sparse import diags
from scipy.special import roots_hermite
from matrix_trinity.gaussian_partial_trace import GaussianBathKernel
from matrix_trinity.quantum_dynamics import QuantumDynamics, PHASE_PER_CM_FS
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates, harmonic_overlap_matrix
from matrix_trinity.vibronic_td_rates import native_gaussian_bath_correlation, finite_initial_harmonic_correlation
from matrix_trinity.vibronic_rates import analytic_bath_nonradiative_rate, GOLDEN_RULE_FACTOR
from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator


def fixture(active=(0,), embedding=False, native=False):
    a, b = .27, -.19
    r1 = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]])
    r2 = np.array([[1., 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    model = HarmonicVibronicModel(np.array([110., 170., 230.]), np.array([140., 190., 260.]),
        r2@r1, np.array([.4, -.2, .6]), -1000., np.zeros(3), np.zeros((3, 3)))
    initial = FiniteVibrationalStates(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        np.array([700.]), np.array([[.8], [.5j], [np.sqrt(.11)*np.exp(.3j)]]),
        model.initial_frequencies_cm, {})
    active = np.asarray(active, int)
    basis = (np.arange(4)[:, None] if len(active) == 1 else
             np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))
    harmonic = (basis+.5)@model.final_frequencies_cm[active]
    h = np.diag(harmonic).astype(complex)
    h[0, 1] = 12.+3j; h[1, 0] = h[0, 1].conjugate()
    h[1, 2] = h[2, 1] = 7.
    if native:
        x, w = roots_hermite(16)
        f = np.empty((4, len(x))); f[0] = np.pi**(-.25); f[1] = np.sqrt(2)*x*f[0]
        for k in range(2, 4):
            f[k] = np.sqrt(2/k)*x*f[k-1]-np.sqrt((k-1)/k)*f[k-2]
        f *= np.sqrt(w)
        residual = 35*(1-np.cos(.7*x))
        operator = NativeTensorQuadratureOperator(basis, [f], residual, reference=diags(harmonic))
        h = np.diag(harmonic)+(f*residual)@f.T
    else:
        operator = h
    transform = None
    if embedding:
        rng = np.random.default_rng(77)
        transform = np.linalg.qr(rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4)))[0][:, :2]
        h = transform.conj().T@h@transform
        operator = h
    e = np.linalg.eigvalsh(h)
    dynamics = QuantumDynamics(operator, energy_bounds_cm=(float(e[0]-1), float(e[-1]+1)),
                               coordinate_id='qualified-active')
    kernel = GaussianBathKernel(model, initial, basis, active, kind='absorption', embedding=transform)
    bath = np.setdiff1d(np.arange(3), active)
    states = np.array(list(itertools.product(range(20), repeat=len(bath))))
    full = np.zeros((len(basis)*len(states), 3), int)
    full[:, active] = np.repeat(basis, len(states), axis=0)
    full[:, bath] = np.tile(states, (len(basis), 1))
    overlap, _ = harmonic_overlap_matrix(model, initial.basis, full)
    packets = (overlap@initial.eigenvectors[:, 0]).reshape(len(basis), len(states))
    if transform is not None:
        packets = transform.conj().T@packets
    return model, initial, kernel, dynamics, h, packets, (states+.5)@model.final_frequencies_cm[bath]


@pytest.mark.parametrize('active', [(0,), (2, 0)])
@pytest.mark.parametrize('embedding', [False, True])
def test_coupled_analytic_bath_matches_explicit_complex_source(active, embedding):
    _, _, kernel, dynamics, h, packets, bath_energies = fixture(active, embedding)
    times = np.array([0., 13., 41., 119.])
    coupling = np.array([2e-4, 1e-4j])
    actual = native_gaussian_bath_correlation(dynamics, kernel, coupling, times,
        source_coordinate_id='qualified-active', tolerance=1e-12)
    e, u = np.linalg.eigh(h)
    weights = abs(u.conj().T@packets)**2
    gaps = kernel.initial_energy_cm-e[:, None]-bath_energies[None, :]
    expected = np.array([np.sum(weights*np.exp(1j*gaps*t*PHASE_PER_CM_FS)) for t in times])
    np.testing.assert_allclose(actual['values'], expected[:, None]*abs(coupling)**2,
                               atol=3e-20, rtol=3e-11)
    assert not actual['diagnostics']['spectator_sampling_used']
    assert not actual['diagnostics']['initial_coefficients_pruned']
    assert not actual['diagnostics']['active_spectator_factorization_assumed']
    assert kernel.diagnostics['active_modes'] == list(active)


def test_native_tensor_action_and_fgr_match_explicit_bath_spectrum():
    _, _, kernel, dynamics, h, packets, bath_energies = fixture(native=True)
    sigma, coupling = 100., np.array([2e-4, 1e-4j])
    result = analytic_bath_nonradiative_rate(dynamics, kernel, coupling, np.arange(0., 4001., 2.),
        source_coordinate_id='qualified-active', gaussian_sigma_cm=sigma, tolerance=1e-12)
    e, u = np.linalg.eigh(h)
    energies = e[:, None]+bath_energies[None, :]-kernel.initial_energy_cm
    expected = GOLDEN_RULE_FACTOR*np.sum(abs(coupling)**2)*np.sum(
        abs(u.conj().T@packets)**2*np.exp(-.5*(energies/sigma)**2)/(sigma*np.sqrt(2*np.pi)))
    np.testing.assert_allclose(result['rate_s_1'], expected, atol=.01, rtol=2e-10)
    assert result['diagnostics']['propagation_bound_s_1'] is not None
    assert not result['diagnostics']['frequency_weighting_applied']


def test_empty_active_space_matches_shared_full_harmonic_trace():
    model, initial, *_ = fixture()
    times = np.array([0., 13., 41., 119.])
    coupling = np.array([2e-4])
    kernel = GaussianBathKernel(model, initial, np.zeros((1, 0), int), [], kind='absorption')
    dynamics = QuantumDynamics(diags([0.], format='dia'), energy_bounds_cm=(0., 0.), coordinate_id='empty')
    actual = native_gaussian_bath_correlation(dynamics, kernel, coupling, times, source_coordinate_id='empty')
    wanted = finite_initial_harmonic_correlation(model, initial, coupling, times, kind='absorption')
    np.testing.assert_allclose(actual['values'], wanted['values'], atol=2e-21, rtol=1e-13)


def test_diagonal_native_embedding_reuses_shared_linear_phase_table():
    model, initial, kernel, dynamics, h, *_ = fixture(embedding=True)
    times = np.array([0., 13., 41., 119.])
    coupling = np.array([2e-4])
    reference = native_gaussian_bath_correlation(dynamics, kernel, coupling, times,
        source_coordinate_id='qualified-active', tolerance=1e-12)
    energies, vectors = np.linalg.eigh(h)
    transformed = GaussianBathKernel(model, initial, np.arange(4)[:, None], [0],
        kind='absorption', embedding=kernel.embedding@vectors)
    diagonal = QuantumDynamics(diags(energies, format='dia'),
        energy_bounds_cm=(float(energies[0]), float(energies[-1])), coordinate_id='diagonal')
    actual = native_gaussian_bath_correlation(diagonal, transformed, coupling, times,
        source_coordinate_id='diagonal')
    np.testing.assert_allclose(actual['values'], reference['values'], atol=3e-21, rtol=3e-12)
    assert actual['diagnostics']['diagonal_phases_reused']
    assert actual['diagnostics']['active_propagator_storage_entries'] == len(times)*2
    assert actual['diagnostics']['operator_vector_products'] == 0


def test_guards_fail_before_large_pair_or_propagator_allocation():
    model, initial, kernel, dynamics, *_ = fixture()
    with pytest.raises(MemoryError, match='pairs'):
        GaussianBathKernel(model, initial, np.arange(1000)[:, None], [0],
                           kind='absorption', maximum_integrals=10)
    with pytest.raises(MemoryError, match='workspace'):
        GaussianBathKernel(model, initial, np.arange(4)[:, None], [0],
                           kind='absorption', maximum_workspace_bytes=1)
    with pytest.raises(MemoryError, match='lowering chain'):
        GaussianBathKernel(model, initial, np.array([[10**12]]), [0], kind='absorption')
    with pytest.raises(ValueError, match='embedding'):
        GaussianBathKernel(model, initial, np.arange(4)[:, None], [0],
                           kind='absorption', embedding=np.ones((4, 2)))
    with pytest.raises(MemoryError, match='workspace'):
        native_gaussian_bath_correlation(dynamics, kernel, [1e-4], [0., 1.],
            source_coordinate_id='qualified-active', maximum_workspace_bytes=1)
    with pytest.raises(ValueError, match='identities'):
        native_gaussian_bath_correlation(dynamics, kernel, [1e-4], [0., 1.],
            source_coordinate_id='wrong')


def test_excited_initial_level_and_empty_bath_match_direct_finite_overlaps():
    model, initial, *_ = fixture()
    coefficients, _ = np.linalg.qr(np.column_stack([initial.eigenvectors[:, 0], [0., 0., 1.]]))
    source = FiniteVibrationalStates(initial.basis, np.array([700., 850.]), coefficients,
                                    initial.frequencies_cm, {})
    active = np.array([2, 0, 1])
    basis = np.vstack([np.zeros((1, 3), int), np.eye(3, dtype=int)])
    kernel = GaussianBathKernel(model, source, basis, active, kind='absorption', initial_level=1)
    h = np.diag([100., 200., 300., 400.]).astype(complex)
    h[0, 1] = 3j; h[1, 0] = -3j
    dynamics = QuantumDynamics(h, energy_bounds_cm=(90., 410.), coordinate_id='no-bath')
    times = np.array([0., 13., 41.])
    actual = native_gaussian_bath_correlation(dynamics, kernel, [2e-4], times,
        source_coordinate_id='no-bath', tolerance=1e-12)
    full = np.zeros_like(basis); full[:, active] = basis
    overlap, _ = harmonic_overlap_matrix(model, source.basis, full)
    energies, vectors = np.linalg.eigh(h)
    weights = abs(vectors.conj().T@overlap@coefficients[:, 1])**2
    expected = np.exp(1j*(kernel.initial_energy_cm-energies)[None, :]
        *PHASE_PER_CM_FS*times[:, None])@weights*4e-8
    np.testing.assert_allclose(actual['values'][:, 0], expected, rtol=3e-12, atol=3e-21)
    assert kernel.bath_zero_point_cm == 0.
    assert kernel.diagnostics['spectator_modes'] == []
