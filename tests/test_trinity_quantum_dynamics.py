"""Operator-action dynamics versus independent algebra and resolved references."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator

from matrix_trinity.occupation_operators import LadderPolynomial, OccupationTransitionOperator
from matrix_trinity.quantum_dynamics import (
    QuantumDynamics, LadderDynamicsOperator, contact_dynamics_property,
    sum_dynamics_operators, correlation_emission_spectrum, SecularRadiativeDynamics,
    EINSTEIN_PER_CM3_AU2, PHASE_PER_CM_FS,
)


def test_compiled_ladder_action_and_adjoint_on_irregular_basis():
    basis = np.array([[1, 1], [0, 0], [3, 0], [0, 2], [1, 0], [2, 1]])
    p = LadderPolynomial(2, {((1, 0), (0, 0)): 2j,
                             ((0, 1), (1, 0)): -.7,
                             ((1, 1), (0, 1)): .3}, 'internal-test')
    compiled = LadderDynamicsOperator(p, basis)
    reference = np.zeros((len(basis), len(basis)), complex)
    lookup = {tuple(row): i for i, row in enumerate(basis)}
    transitions = OccupationTransitionOperator([p], units='au').transitions(basis)
    for source, target, value in zip(transitions.initial_rows, transitions.final_occupations, transitions.amplitudes):
        if tuple(target) in lookup:
            reference[lookup[tuple(target)], source] += value[0]
    rng = np.random.default_rng(92)
    vectors = rng.normal(size=(len(basis), 3))+1j*rng.normal(size=(len(basis), 3))
    np.testing.assert_allclose(compiled@vectors, reference@vectors, atol=3e-15)
    np.testing.assert_allclose(compiled.H@vectors, reference.conj().T@vectors, atol=3e-15)
    with pytest.raises(MemoryError):
        LadderDynamicsOperator(p, basis, maximum_term_actions=1)@vectors


def test_contact_actions_project_after_external_intermediates():
    rng = np.random.default_rng(219)
    n = 7
    def random():
        return rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
    raw = [random() for _ in range(5)]
    orders = tuple((a+a.conj().T)/2 for a in raw[:3])
    s1, s2 = ((a-a.conj().T)*.03 for a in raw[3:])
    embedding = np.eye(n)[:, [0, 2, 4]]
    def comm(a, b):return a@b-b@a
    expected = (orders[0], orders[1]+comm(orders[0], s1),
                orders[2]+comm(orders[1], s1)+comm(orders[0], s2)+.5*comm(comm(orders[0], s1), s1))
    effective = contact_dynamics_property(orders, s1, s2, embedding=embedding)
    x = rng.normal(size=(3, 2))+1j*rng.normal(size=(3, 2))
    for op, value in zip(effective, expected):
        np.testing.assert_allclose(op@x, embedding.T@value@embedding@x, atol=3e-15)
        np.testing.assert_allclose(op.H@x, op@x, atol=3e-15)
    np.testing.assert_allclose(sum_dynamics_operators(effective)@x,
                               sum(embedding.T@v@embedding for v in expected)@x, atol=4e-15)
    with pytest.raises(ValueError, match='anti-Hermitian'):
        contact_dynamics_property(orders, np.eye(n), s2)


@pytest.mark.parametrize('matrix_free', [False, True])
def test_chebyshev_packets_and_correlations_match_exponential(matrix_free):
    h = np.array([[800, 80j, 15], [-80j, 1200, 34], [15, 34, 1900]], complex)
    operator = LinearOperator(h.shape, matvec=lambda x:h@x, matmat=lambda x:h@x, dtype=complex) if matrix_free else h
    q = QuantumDynamics(operator, energy_bounds_cm=(650, 2100), coordinate_id='test')
    rng = np.random.default_rng(302)
    x = rng.normal(size=(3, 2))+1j*rng.normal(size=(3, 2))
    times = np.linspace(0, 230, 23)
    expected = np.array([expm(-1j*h*PHASE_PER_CM_FS*t)@x for t in times])
    result = q.propagate(x, times, tolerance=1e-12)
    np.testing.assert_allclose(result['values'], expected, atol=3e-12, rtol=2e-12)
    correlation = q.correlate(x, times, tolerance=1e-12, initial_energy_cm=1200)
    np.testing.assert_allclose(correlation['values'], np.einsum('nb,tnb->tb', x.conj(), expected)
                               *np.exp(1j*1200*PHASE_PER_CM_FS*times)[:, None], atol=5e-12)
    assert not correlation['diagnostics']['stores_time_dependent_wavefunctions']


def test_bounds_and_resource_guards():
    h = np.diag([1., 3.]); x = np.ones(2)
    q = QuantumDynamics(h, energy_bounds_cm=(1, 1), coordinate_id='test')
    with pytest.raises(ValueError, match='zero-width'):
        q.propagate(x, [0, 100])
    q = QuantumDynamics(h, energy_bounds_cm=(1, 3), coordinate_id='test', maximum_workspace_bytes=100)
    with pytest.raises(MemoryError, match='workspace'):
        q.propagate(x, [0, 100])
    q = QuantumDynamics(h, energy_bounds_cm=(1, 3), coordinate_id='test', maximum_degree=1)
    with pytest.raises(MemoryError, match='degree'):
        q.propagate(x, [0, 100000])
    q = QuantumDynamics(np.eye(2)*13, energy_bounds_cm=(13, 13), coordinate_id='test')
    np.testing.assert_allclose(q.propagate(x, [0, 100])['values'],
                               np.exp(-1j*13*PHASE_PER_CM_FS*np.array([0, 100]))[:, None]*x)


def test_td_spectrum_reproduces_resolved_emission_and_sum_rule():
    energies = np.array([0., 500., 1500.]); packet = np.array([1., 2., 0.])
    q = QuantumDynamics(diags(energies), energy_bounds_cm=(0, 1500), coordinate_id='test')
    times = np.arange(10001)*1.
    correlation = q.correlate(packet, times, initial_energy_cm=1500, tolerance=1e-11)
    result = correlation_emission_spectrum(correlation, gaussian_sigma_cm=8)
    grid = result['wavenumbers_cm']; density = result['strength_density_au2_per_cm'][:, 0]
    expected = (np.exp(-.5*((grid-1500)/8)**2)+4*np.exp(-.5*((grid-1000)/8)**2))/(8*np.sqrt(2*np.pi))
    np.testing.assert_allclose(density, expected, atol=2e-11, rtol=2e-8)
    assert abs(result['diagnostics']['integrated_strength_au2'][0]-5) < 2e-11
    spacing = grid[1]-grid[0]
    expected_rate = EINSTEIN_PER_CM3_AU2*((1500**3+3*1500*8**2)+4*(1000**3+3*1000*8**2))
    assert abs(result['photon_rate_density_s_inverse_per_cm'].sum()*spacing/expected_rate-1) < 1e-7


def test_event_driven_cascade_is_reproducible_and_reuses_sources():
    n = 12
    basis = np.arange(n)[:, None]
    p = LadderPolynomial(1, {((1,), (0,)): .3, ((0,), (1,)): .3}, 'test')
    op = LadderDynamicsOperator(p, basis)
    zero = diags(np.zeros(n))
    initial = np.zeros(n); initial[3] = 1
    results = []
    for workers in (1, 3):
        engine = SecularRadiativeDynamics(np.arange(n)*1000., (op, zero, zero), coordinate_id='test')
        report = engine.sample(initial, trajectories=1000, frequency_edges_cm=[0, 900, 1100, 2000], seed=493, workers=workers)
        results.append(report)
        np.testing.assert_allclose(report['photon_yield_per_bin'], [0, 3, 0])
        np.testing.assert_allclose(report['mean_observables'][1:4], [3, 3000, 0])
        assert engine.source_evaluations == 4
        assert report['diagnostics']['dipole_vector_actions'] == 12
        rates = [EINSTEIN_PER_CM3_AU2*1000**3*.3**2*k for k in (1, 2, 3)]
        expected_time = sum(1/r for r in rates)
        assert abs(report['mean_observables'][0]-expected_time) < 5*report['observable_standard_errors'][0]
    np.testing.assert_array_equal(results[0]['mean_observables'], results[1]['mean_observables'])
    np.testing.assert_array_equal(results[0]['observable_standard_errors'], results[1]['observable_standard_errors'])


def test_dark_states_degeneracy_and_frequency_range_are_explicit():
    e = np.array([0., 0., 1000.]); mu = np.ones((3, 3))
    engine = SecularRadiativeDynamics(e, (mu, mu*0, mu*0), coordinate_id='test')
    assert engine.outgoing(0)[2] == 0
    report = engine.sample([0, 0, 1], trajectories=100, frequency_edges_cm=[0, 500], seed=3)
    assert report['mean_observables'][4] == 1
    assert report['mean_observables'][5] == 0
    with pytest.raises(ValueError):engine.outgoing(-1)


def test_gvpt2_basis_bridge_uses_blocks_and_preserves_rates():
    from types import SimpleNamespace
    from matrix_trinity.quantum_dynamics import gvpt2_quantum_dynamics, stationary_emission_correlation
    h = np.array([[1000., 30.], [30., 1010.]])
    energies, vectors = np.linalg.eigh(h)
    e = np.array([0., *energies])
    result = SimpleNamespace(energies_cm=e, blocks=(dict(indices=[1, 2], eigenvectors=vectors, basis_to_root=[0, 1]),))
    mu = np.array([[0., 1., 2.], [1., 0., .3], [2., .3, 0.]])
    zero = np.zeros_like(mu)
    bridge = gvpt2_quantum_dynamics(result, [mu, zero, zero], coordinate_id='test')
    u = np.eye(3);u[1:, 1:] = vectors
    expected = u.T@mu@u
    np.testing.assert_allclose(bridge['dipoles_eigenbasis_au'][0]@np.eye(3), expected, atol=1e-15)
    targets, rates, total = bridge['radiative'].outgoing(2)
    np.testing.assert_allclose(rates, EINSTEIN_PER_CM3_AU2*(e[2]-e[targets])**3*expected[targets, 2]**2)
    correlation = stationary_emission_correlation(e, 2, bridge['dipoles_eigenbasis_au'], np.arange(11)*10., coordinate_id='test')
    assert abs(correlation['diagnostics']['exact_total_emission_rate_s_inverse']-total) < 1e-11


def test_prepared_command_runs_compiled_operators(tmp_path):
    from matrix_trinity.quantum_dynamics import main
    path = tmp_path/'prepared.npz'; out = tmp_path/'dynamics.npz'
    np.savez(path, energies_cm=[0, 1000, 2000], basis=np.arange(3)[:, None],
             initial_population=[0., 0., 1.], frequency_edges_cm=[0, 900, 1100, 2100],
             creation=[[1], [0]], annihilation=[[0], [1]],
             dipole_coefficients_au=[[.2, .2], [0, 0], [0, 0]],
             coordinate_id='test', basis_representation='energy_eigenbasis')
    assert main(['--input', str(path), '--output', str(out), '--time-points', '33',
                 '--trajectories', '20', '--workers', '2']) == 0
    with np.load(out, allow_pickle=False) as data:
        np.testing.assert_allclose(data['photon_yield_per_bin'], [0, 2, 0])
        assert 'compiled normal-ordered' in str(data['diagnostics_json'])


def test_rate_export_reuses_sources_and_limits_work():
    e = np.array([0., 400., 800., 1200.]); mu = np.ones((4, 4))*.1
    engine = SecularRadiativeDynamics(e, (mu, mu*0, mu*0), coordinate_id='test', maximum_source_evaluations=2)
    reference = engine.rate_reference(np.arange(4)[:, None], [3], maximum_pairs=3)
    assert len(reference.pairs) == 3
    assert engine.source_evaluations == 1
    assert reference.provenance['pairwise_moment_acquisition'] is False
    np.testing.assert_allclose(reference.rates_s_inverse,
        EINSTEIN_PER_CM3_AU2*(e[3]-e[:3])**3*.01)
    engine.rate_reference(np.arange(4)[:, None], [3], maximum_pairs=3)
    assert engine.source_evaluations == 1
    with pytest.raises(MemoryError, match='pair budget'):
        engine.rate_reference(np.arange(4)[:, None], [3], maximum_pairs=2)
    engine.outgoing(2)
    with pytest.raises(MemoryError, match='source-evaluation'):
        engine.outgoing(1)


def test_native_reduced_contact_action_matches_expanded_effective_property():
    from itertools import product
    from matrix_trinity.quantum_dynamics import reduced_field_dynamics_properties
    from matrix_trinity import SonicPropertyDerivatives
    from matrix_trinity.reduced_transition_polynomials import (
        prepare_reduced_transition_field, reduced_property_coefficients, evaluate_reduced_transition,
    )
    from tests.test_trinity_reduced_transition_polynomials import _case
    rng, tensors, _, _ = _case(2, True)
    prepared = prepare_reduced_transition_field(*tensors)
    arrays = tuple(rng.normal(size=(2,)+(2,)*rank) for rank in (1, 2, 3))
    derivatives = SonicPropertyDerivatives(*arrays)
    basis = np.array([s for s in product(range(10), repeat=2) if sum(s) <= 9])
    retained = np.flatnonzero(basis.sum(axis=1) <= 2)
    actions = reduced_field_dynamics_properties(prepared, derivatives, basis, coordinate_id='test', retained_rows=retained)
    coefficients = reduced_property_coefficients(prepared, *arrays)
    states = [tuple(row) for row in basis[retained]]
    for component in range(2):
        for rank in range(3):
            expected = np.array([[evaluate_reduced_transition(coefficients[rank], initial, final, 2)[component]
                                  for initial in states] for final in states])
            actual = actions['orders'][component][rank]@np.eye(len(states))
            np.testing.assert_allclose(actual, expected, atol=5e-13, rtol=5e-12)
    assert actions['diagnostics']['native_contact_operator_actions']


def test_public_dynamics_exports():
    import matrix_trinity
    assert matrix_trinity.QuantumDynamics is QuantumDynamics
    assert 'QuantumDynamics' in matrix_trinity.__all__
    assert 'reduced_field_dynamics_properties' in matrix_trinity.__all__


def test_restart_rate_columns_tracks_unknown_sources_and_matches_jump_model():
    energies = np.array([0., 500., 1500.])
    columns = {0: (np.array([], int), []), 2: (np.array([0, 1]), [1., 3.])}
    resumed = SecularRadiativeDynamics.from_rate_columns(energies, columns, coordinate_id='saved')
    sample = resumed.sample([0, 0, 1], trajectories=4000, frequency_edges_cm=[0, 2000], seed=81, workers=2)
    assert abs(sample['unresolved_first_hit_probability']-.75) < 5*sample['unresolved_first_hit_standard_error']
    assert sample['mean_observables'][1] == 1
    assert abs(sample['mean_observables'][5]) < 1e-12
    assert sample['diagnostics']['dipole_vector_actions'] == 0
    with pytest.raises(KeyError, match='unacquired'):
        resumed.outgoing(1)
    with pytest.raises(ValueError, match='downward'):
        SecularRadiativeDynamics.from_rate_columns(energies, {0: (np.array([1]), [1.])}, coordinate_id='saved')
    with pytest.raises(ValueError, match='downward'):
        SecularRadiativeDynamics.from_rate_columns(energies, {2: (np.array([0]), [-1.])}, coordinate_id='saved')
    complete = SecularRadiativeDynamics.from_rate_columns(energies,
        {**columns, 1: (np.array([0]), [2.])}, coordinate_id='saved')
    mu = np.zeros((3, 3))
    for source, (targets, rates, _) in complete._rate_columns.items():
        for target, rate in zip(targets, rates):
            mu[target, source] = mu[source, target] = np.sqrt(rate/(EINSTEIN_PER_CM3_AU2*(energies[source]-energies[target])**3))
    native = SecularRadiativeDynamics(energies, [mu, mu*0, mu*0], coordinate_id='saved')
    kwargs = dict(trajectories=300, frequency_edges_cm=[0, 2000], seed=9)
    a, b = complete.sample([0, 0, 1], **kwargs), native.sample([0, 0, 1], **kwargs)
    np.testing.assert_allclose(a['mean_observables'], b['mean_observables'], atol=1e-14)
    assert a['unresolved_first_hit_probability'] == 0
