import itertools
import numpy as np
import pytest
from scipy.sparse import diags
from scipy.special import roots_hermite

from matrix_trinity.gaussian_partial_trace import gaussian_partial_number_trace
from matrix_trinity.gaussian_hermite import hermite_recurrence_plan, hermite_coefficients
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, harmonic_gaussian_generator
from matrix_trinity.vibronic_variational import FiniteVibrationalStates, harmonic_overlap_matrix
from matrix_trinity.vibronic_td_rates import (finite_initial_harmonic_correlation,
    nonradiative_doorway_correlation, nonradiative_rate_from_correlation,
    spectator_doorway_correlation, prepared_spectator_correlation)
from matrix_trinity.quantum_dynamics import QuantumDynamics, PHASE_PER_CM_FS
from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR, time_dependent_nonradiative_rate


def model_fixture():
    angle = .23
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return HarmonicVibronicModel(np.array([100., 160.]), np.array([130., 180.]),
        rotation, np.array([.3, .5]), 310., np.zeros(3), np.zeros((3, 2)))


@pytest.mark.parametrize('phase', [0., .017, .061])
def test_partial_trace_retains_active_spectator_correlations(phase):
    model = model_fixture()
    g = harmonic_gaussian_generator(model)
    traced = gaussian_partial_number_trace(g['matrix'], g['linear'], g['log_ground'],
        [3], [np.exp(-1j*180*phase)])
    retained = np.array([[i, 0, a] for i in range(2) for a in range(3)])
    pairs = np.column_stack([np.repeat(retained, len(retained), axis=0),
                            np.tile(retained, (len(retained), 1))])
    plan = hermite_recurrence_plan(pairs, 0, 10000)
    actual = hermite_coefficients(traced['matrix'], traced['linear'],
        traced['constant'], plan).reshape(len(retained), len(retained))
    source = np.array([[0, 0], [1, 0]])
    target = np.array([[a, s] for a in range(3) for s in range(30)])
    overlap, _ = harmonic_overlap_matrix(model, source, target)
    wanted = np.zeros_like(actual)
    for left, (i, _, a) in enumerate(retained):
        for right, (j, _, b) in enumerate(retained):
            wanted[left, right] = sum(overlap[a*30+s, i].conjugate()*overlap[b*30+s, j]
                *np.exp(-1j*180*phase*s) for s in range(30))
    np.testing.assert_allclose(actual, wanted, atol=3e-14, rtol=2e-12)
    assert traced['diagnostics']['active_spectator_factorization_assumed'] is False


def test_finite_complex_initial_state_and_infinite_harmonic_final_sum():
    model = model_fixture()
    initial = FiniteVibrationalStates(np.array([[0, 0], [1, 0]]), np.array([160.]),
        np.array([[.8], [.6j]]), model.initial_frequencies_cm, {})
    times = np.array([0., 11., 48., 137.])
    couplings = np.array([2e-4, 1e-4j])
    actual = finite_initial_harmonic_correlation(model, initial, couplings, times, kind='absorption')
    final = np.array(list(itertools.product(range(18), repeat=2)))
    overlap, _ = harmonic_overlap_matrix(model, initial.basis, final)
    weights = abs(overlap@initial.eigenvectors[:, 0])**2
    final_energy = (final+.5)@model.final_frequencies_cm+model.electronic_gap_cm
    expected = (np.exp(1j*(initial.energies_cm[0]-final_energy)[None, :]
        *PHASE_PER_CM_FS*times[:, None])@weights)[:, None]*abs(couplings)**2
    np.testing.assert_allclose(actual['values'], expected, atol=2e-20, rtol=3e-12)
    assert actual['diagnostics']['spectator_sampling_used'] is False
    with pytest.raises(MemoryError):
        finite_initial_harmonic_correlation(model, initial, couplings, times,
                                           kind='absorption', maximum_integrals=1)


def test_nonradiative_bridge_reuses_shared_dynamics_without_photon_weighting():
    energy = np.array([900., 1100.])
    h = diags(energy)
    dynamics = QuantumDynamics(h, energy_bounds_cm=(800., 1200.), coordinate_id='common')
    source = np.array([[2e-4, 1e-4j], [1e-4j, 3e-4]])
    times = np.arange(0., 4001., 2.)
    correlation = nonradiative_doorway_correlation(dynamics, source, times,
        initial_energy_cm=1000., source_coordinate_id='common', tolerance=1e-12)
    result = nonradiative_rate_from_correlation(correlation, gaussian_sigma_cm=100.,
                                               channel_weights=[1., .5])
    density = (abs(source)**2*np.array([1., .5])).sum(axis=1)
    expected = GOLDEN_RULE_FACTOR*np.sum(density*np.exp(-.5*((energy-1000)/100)**2)
                                        /(np.sqrt(2*np.pi)*100))
    np.testing.assert_allclose(result['rate_s_1'], expected, rtol=2e-11)
    facade=time_dependent_nonradiative_rate(dynamics,source,times,
        initial_energy_cm=1000.,source_coordinate_id='common',gaussian_sigma_cm=100.,
        channel_weights=[1.,.5],tolerance=1e-12)
    np.testing.assert_allclose(facade['rate_s_1'],result['rate_s_1'],rtol=1e-14)
    assert not result['diagnostics']['frequency_weighting_applied']
    assert result['diagnostics']['gaussian_time_tail_bound_s_1'] >= 0
    with pytest.raises(ValueError, match='coordinate'):
        nonradiative_doorway_correlation(dynamics, source, times,
            initial_energy_cm=1000., source_coordinate_id='different')
    with pytest.raises(ValueError, match='Hartree'):
        nonradiative_rate_from_correlation(dict(correlation, correlation_units='dipole_squared'),
                                          gaussian_sigma_cm=100.)


def test_native_potential_action_td_matches_independent_resolved_reference():
    x, w = roots_hermite(24)
    f = np.empty((8, len(x))); f[0] = np.pi**(-.25); f[1] = np.sqrt(2)*x*f[0]
    for k in range(2, len(f)):
        f[k] = np.sqrt(2/k)*x*f[k-1]-np.sqrt((k-1)/k)*f[k-2]
    f *= np.sqrt(w)
    # A bounded periodic native function is used directly, without a QFF expansion.
    residual = 35*(1-np.cos(.7*x))
    h = NativeTensorQuadratureOperator(np.arange(8)[:, None], [f], residual,
        reference=diags((np.arange(8)+.5)*180.))
    dense = np.diag((np.arange(8)+.5)*180.)+(f*residual)@f.T
    e, u = np.linalg.eigh(dense)
    source = np.array([1., .2j, .1, 0, 0, 0, 0, 0])*2e-4
    dynamics = QuantumDynamics(h, energy_bounds_cm=(float(e.min()-1), float(e.max()+1)),
                               coordinate_id='native')
    correlation = nonradiative_doorway_correlation(dynamics, source, np.arange(0., 4001., 2.),
        initial_energy_cm=250., source_coordinate_id='native', tolerance=1e-12)
    result = nonradiative_rate_from_correlation(correlation, gaussian_sigma_cm=80.)
    expected = GOLDEN_RULE_FACTOR*np.sum(abs(u.conj().T@source)**2
        *np.exp(-.5*((e-250)/80)**2)/(np.sqrt(2*np.pi)*80))
    np.testing.assert_allclose(result['rate_s_1'], expected, rtol=2e-11)


def test_partial_trace_rejects_unbounded_weights():
    with pytest.raises(ValueError, match='weights'):
        gaussian_partial_number_trace(np.zeros((2, 2)), np.zeros(2), 0., [1], [1.2])


def correlated_native_fixture():
    from dataclasses import replace
    from scipy.sparse import csr_matrix
    from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian, SparseSpectatorObservable
    model = replace(model_fixture(), electronic_gap_cm=-200.)
    initial = FiniteVibrationalStates(np.array([[0, 0], [1, 0]]), np.array([160.]),
        np.array([[.8], [.6j]]), model.initial_frequencies_cm, {})
    matrix = np.diag((np.arange(3)+.5)*130.)+np.array([[0., 12., 3.], [12., 4., 8.], [3., 8., 7.]])
    final = SparseVibrationalHamiltonian(np.arange(3)[:, None], np.array([130.]), csr_matrix(matrix), {})
    provider = SparseSpectatorObservable(model, initial, final, np.array([0]), [2e-4, 1e-4j],
        kind='absorption', gaussian_sigma_cm=80., matrix_zero_tolerance=0., workers=1)
    return model, initial, matrix, provider


def test_correlated_native_spectators_match_shared_analytic_trace():
    model, initial, matrix, provider = correlated_native_fixture()
    states = np.arange(30)[:, None]
    doorway = provider.conditional_doorways(states)
    e, u = np.linalg.eigh(matrix)
    engine = QuantumDynamics(matrix, energy_bounds_cm=(float(e[0]-1), float(e[-1]+1)),
                             coordinate_id=doorway['source_coordinate_id'])
    times = np.array([0., 11., 48., 137.])
    actual = spectator_doorway_correlation(engine, doorway['source_hartree'], times,
        spectator_energies_cm=doorway['spectator_energies_cm'],
        initial_energy_cm=doorway['initial_energy_cm'],
        source_coordinate_id=doorway['source_coordinate_id'], tolerance=1e-12)
    g = harmonic_gaussian_generator(model)
    selected = np.array([0, 2, 3])  # second initial variable is identically vacuum
    retained = np.array([[i, a] for i in range(2) for a in range(3)])
    pairs = np.column_stack([np.repeat(retained, 6, axis=0), np.tile(retained, (6, 1))])
    plan = hermite_recurrence_plan(pairs, 0, 10000)
    coefficients = initial.eigenvectors[:, 0]
    expected = []
    for t in times:
        phase = t*PHASE_PER_CM_FS
        trace = gaussian_partial_number_trace(g['matrix'][np.ix_(selected, selected)],
            g['linear'][selected], g['log_ground'], [2], [np.exp(-1j*180.*phase)])
        joint = hermite_coefficients(trace['matrix'], trace['linear'], trace['constant'], plan).reshape(2, 3, 2, 3)
        kernel = np.einsum('i,iajb,j->ab', coefficients.conj(), joint, coefficients)
        propagator = (u*np.exp(-1j*e*phase))@u.T
        expected.append(np.sum(kernel*propagator)*np.exp(1j*(160.+200.-90.)*phase)*5e-8)
    np.testing.assert_allclose(actual['values'][:, 0], expected, atol=2e-20, rtol=5e-12)
    assert not actual['diagnostics']['active_spectator_factorization_assumed']
    assert provider.evaluated_spectators == 0
    assert provider.persistent_cache_writes == 0
    with pytest.raises(MemoryError):
        provider.conditional_doorways(states, maximum_workspace_bytes=1)


def test_conditional_spectator_fgr_matches_existing_frequency_domain_observable():
    _, _, matrix, provider = correlated_native_fixture()
    states = np.arange(8)[:, None]
    doorway = provider.conditional_doorways(states)
    e = np.linalg.eigvalsh(matrix)
    engine = QuantumDynamics(matrix, energy_bounds_cm=(float(e[0]-1), float(e[-1]+1)),
                             coordinate_id=doorway['source_coordinate_id'])
    weights = np.linspace(.5, 1.5, len(states))  # deliberately not normalized
    result = time_dependent_nonradiative_rate(engine, doorway['source_hartree'], np.arange(0., 4001., 2.),
        spectator_energies_cm=doorway['spectator_energies_cm'], spectator_weights=weights,
        initial_energy_cm=doorway['initial_energy_cm'], source_coordinate_id=doorway['source_coordinate_id'],
        gaussian_sigma_cm=80., tolerance=1e-12)
    expected = GOLDEN_RULE_FACTOR*(provider.anharmonic(states)@weights)
    np.testing.assert_allclose(result['rate_s_1'], expected, atol=1e-2, rtol=2e-8)
    separate = spectator_doorway_correlation(engine, doorway['source_hartree'], np.arange(0., 4001., 2.),
        spectator_energies_cm=doorway['spectator_energies_cm'], spectator_weights=weights,
        initial_energy_cm=doorway['initial_energy_cm'], source_coordinate_id=doorway['source_coordinate_id'],
        tolerance=1e-12, reduce_spectators=False)
    per_state = nonradiative_rate_from_correlation(separate, gaussian_sigma_cm=80.)
    np.testing.assert_allclose(per_state['rates_by_channel_s_1'],
        GOLDEN_RULE_FACTOR*provider.anharmonic(states)*weights, atol=1e-2, rtol=2e-8)
    assert not result['correlation']['diagnostics']['spectator_weights_normalized']
    with pytest.raises(ValueError, match='weights'):
        spectator_doorway_correlation(engine, doorway['source_hartree'], [0., 1.],
            spectator_energies_cm=doorway['spectator_energies_cm'], spectator_weights=-weights,
            initial_energy_cm=doorway['initial_energy_cm'], source_coordinate_id=doorway['source_coordinate_id'])


def test_diagonal_phase_reuse_matches_chebyshev_for_complex_batches():
    energies = np.array([-30., 190., 410.])
    source = np.array([[.8, .1j], [.2j, -.3], [.1, .6j]])
    times = np.linspace(0., 1000., 31)
    fast = QuantumDynamics(diags(energies, format='dia'), energy_bounds_cm=(-30., 410.),
        coordinate_id='same', maximum_degree=1, maximum_workspace_bytes=12000)
    reference = QuantumDynamics(diags(energies, format='csr'), energy_bounds_cm=(-30., 410.),
        coordinate_id='same')
    np.testing.assert_allclose(fast.propagate(source, times)['values'],
        reference.propagate(source, times, tolerance=1e-12)['values'], rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(fast.correlate(source, times)['values'],
        reference.correlate(source, times, tolerance=1e-12)['values'], rtol=3e-12, atol=3e-12)
    single = fast.correlate(source[:, 0], times)
    assert single['values'].shape == (len(times),)
    assert single['diagnostics']['operator_vector_products'] == 0
    assert single['diagnostics']['relative_propagator_error_bound'] == 0
    with pytest.raises(ValueError, match='enclose'):
        QuantumDynamics(diags(energies), energy_bounds_cm=(0., 410.), coordinate_id='bad')


def test_prepared_native_window_reuse_has_separate_omission_bound():
    from matrix_trinity.vibronic_spectral_cache import PreparedGaussianSpectrum
    _, _, matrix, provider = correlated_native_fixture()
    doorway = provider.conditional_doorways(np.arange(8)[:, None])
    e, u = np.linalg.eigh(matrix)
    # Complex eigenvector gauge must cancel from every physical observable.
    u = u*np.exp(1j*np.array([.3, -.8, 1.2]))
    prepared = PreparedGaussianSpectrum(e[:2], u[:, :2], float(e[2]),
                                       doorway['source_coordinate_id'], {})
    times = np.arange(0., 4001., 2.)
    correlation = prepared_spectator_correlation(prepared, doorway['source_hartree'], times,
        spectator_energies_cm=doorway['spectator_energies_cm'], initial_energy_cm=doorway['initial_energy_cm'],
        source_coordinate_id=doorway['source_coordinate_id'], maximum_workspace_bytes=1024**2)
    result = nonradiative_rate_from_correlation(correlation, gaussian_sigma_cm=80.)
    full = GOLDEN_RULE_FACTOR*sum(provider.anharmonic(np.arange(8)[:, None]))
    bound = result['diagnostics']['omitted_spectral_strength_bound_s_1']
    doubled = nonradiative_rate_from_correlation(correlation, gaussian_sigma_cm=80., channel_weights=[2.])
    np.testing.assert_allclose(doubled['diagnostics']['omitted_spectral_strength_bound_s_1'], 2*bound)
    assert bound > 0
    assert -1e-2 <= full-result['rate_s_1'] <= bound+1e-2
    assert full-result['rate_s_1'] <= result['diagnostics']['omitted_spectral_gaussian_tail_bound_s_1']+1e-2
    projected = u[:, :2].conj().T@doorway['source_hartree']
    phase = PHASE_PER_CM_FS*times
    expected = np.exp(1j*doorway['initial_energy_cm']*phase)*np.sum(
        (np.exp(-1j*phase[:, None]*e[None, :2])@abs(projected)**2)
        *np.exp(-1j*phase[:, None]*doorway['spectator_energies_cm']), axis=1)
    np.testing.assert_allclose(correlation['values'][:, 0], expected, rtol=2e-13, atol=1e-21)
    assert correlation['diagnostics']['prepared_spectrum_reused']
    assert correlation['diagnostics']['backend'] == 'analytic diagonal phases'
    with pytest.raises(ValueError, match='identities'):
        prepared_spectator_correlation(prepared, doorway['source_hartree'], times,
            spectator_energies_cm=doorway['spectator_energies_cm'], initial_energy_cm=0.,
            source_coordinate_id='wrong')


def test_prepared_exact_blocks_reuse_without_global_eigenvector_matrix():
    from matrix_trinity.vibronic_spectral_cache import PreparedGaussianSpectrum, PreparedBlockGaussianSpectrum
    rows = (np.array([2, 0]), np.array([3, 1]))
    energies = (np.array([100., 270.]), np.array([180., 410.]))
    rotation = np.array([[.8, -.6], [.6, .8]])
    parts = tuple((r, PreparedGaussianSpectrum(e, rotation, None, 'same', {})) for r, e in zip(rows, energies))
    spectrum = PreparedBlockGaussianSpectrum(4, parts, None, 'same', {})
    source = np.array([[.8, .1j], [.2j, -.3], [.1, .6j], [-.4j, .2]])*1e-4
    times = np.array([0., 11., 37.])
    correlation = prepared_spectator_correlation(spectrum, source, times,
        spectator_energies_cm=[90., 270.], initial_energy_cm=700., source_coordinate_id='same')
    expected = np.zeros(len(times), complex)
    for r, e in zip(rows, energies):
        amplitude = rotation.T@source[r]
        for index, time in enumerate(times):
            expected[index] += np.sum(abs(amplitude)**2*np.exp(
                1j*(700.-e[:, None]-np.array([90., 270.]))*PHASE_PER_CM_FS*time))
    np.testing.assert_allclose(correlation['values'][:, 0], expected, atol=1e-22, rtol=2e-14)
    assert not correlation['diagnostics']['eigenvector_matrix_materialized']
