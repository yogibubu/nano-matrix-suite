"""Coherent bath resolution against explicit occupations and analytic trace."""
import itertools
import numpy as np
import pytest
from scipy.special import roots_hermite, gammaln
from matrix_trinity.gaussian_partial_trace import GaussianCoherentBathPackets
from matrix_trinity.vibronic_td_rates import (coherent_bath_correlation,
    native_gaussian_bath_correlation, nonradiative_rate_from_correlation)
from tests.test_native_gaussian_bath import fixture


def quadrature(dimension, order):
    x, w = roots_hermite(order)
    indices = np.array(list(itertools.product(range(order), repeat=2*dimension)))
    nodes = x[indices[:, :dimension]]+1j*x[indices[:, dimension:]]
    weights = np.prod(w[indices], axis=1)/np.pi**dimension
    return nodes, weights


@pytest.mark.parametrize('embedding', [False, True])
def test_coherent_packet_preserves_full_complex_source_and_embedding(embedding):
    model, initial, kernel, _, _, packets, _ = fixture((2, 0), embedding)
    provider = GaussianCoherentBathPackets(model, initial,
        np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), [2, 0],
        kind='absorption', embedding=kernel.embedding)
    for z in [.3+.4j, -.7+.2j, 1.1-.8j]:
        occupations = np.arange(packets.shape[1])
        expected = packets@(z**occupations*np.exp(-.5*gammaln(occupations+1)))
        np.testing.assert_allclose(provider.evaluate([z]), expected, rtol=2e-12, atol=2e-14)
    assert not provider.diagnostics['active_pairs_constructed']
    assert not provider.diagnostics['initial_coefficients_pruned']


@pytest.mark.parametrize('embedding', [False, True])
def test_coherent_quadrature_reconstructs_time_dependent_coupled_kernel(embedding):
    model, initial, kernel, dynamics, *_ = fixture((2, 0), embedding)
    provider = GaussianCoherentBathPackets(model, initial,
        np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), [2, 0],
        kind='absorption', embedding=kernel.embedding)
    nodes, weights = quadrature(1, 12)
    times = np.array([0., 13., 41., 119.])
    source = np.column_stack([provider.evaluate(z) for z in nodes])
    for t in times:
        bra = np.column_stack([provider.evaluate(z, t) for z in nodes])
        actual = (bra.conj()*weights[None, :])@source.T
        np.testing.assert_allclose(actual, kernel.evaluate(t), rtol=3e-10, atol=2e-12)
    actual = coherent_bath_correlation(dynamics, provider, nodes, weights, [2e-4, 1e-4j], times,
        source_coordinate_id='qualified-active', tolerance=1e-12)
    expected = native_gaussian_bath_correlation(dynamics, kernel, [2e-4, 1e-4j], times,
        source_coordinate_id='qualified-active', tolerance=1e-12)
    np.testing.assert_allclose(actual['values'], expected['values'], rtol=3e-10, atol=2e-19)
    assert not actual['diagnostics']['quadrature_or_sampling_error_included']
    assert not actual['diagnostics']['active_pair_table_constructed']


def test_coherent_quadrature_uses_shared_fgr_transform_without_false_tail_bound():
    model, initial, kernel, dynamics, *_ = fixture((2, 0), True)
    provider = GaussianCoherentBathPackets(model, initial,
        np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), [2, 0],
        kind='absorption', embedding=kernel.embedding)
    nodes, weights = quadrature(1, 10)
    # This short grid tests transform identity, not physical time convergence.
    times = np.arange(0., 241., 4.)
    actual = coherent_bath_correlation(dynamics, provider, nodes, weights, [2e-4], times,
        source_coordinate_id='qualified-active', tolerance=1e-12)
    expected = native_gaussian_bath_correlation(dynamics, kernel, [2e-4], times,
        source_coordinate_id='qualified-active', tolerance=1e-12)
    rate = nonradiative_rate_from_correlation(actual, gaussian_sigma_cm=100.)
    reference = nonradiative_rate_from_correlation(expected, gaussian_sigma_cm=100.)
    np.testing.assert_allclose(rate['rate_s_1'], reference['rate_s_1'], rtol=3e-8, atol=.01)
    assert rate['diagnostics']['gaussian_time_tail_bound_s_1'] is None
    assert rate['diagnostics']['propagation_bound_s_1'] is None


def test_coherent_resources_and_node_contract():
    model, initial, _, dynamics, *_ = fixture((2, 0))
    basis = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    with pytest.raises(MemoryError):
        GaussianCoherentBathPackets(model, initial, basis, [2, 0], kind='absorption',
                                    maximum_integrals=1)
    provider = GaussianCoherentBathPackets(model, initial, basis, [2, 0], kind='absorption')
    with pytest.raises(ValueError):
        provider.evaluate([np.nan])
    with pytest.raises(ValueError):
        coherent_bath_correlation(dynamics, provider, [[0.]], [-1.], [1.], [0., 1.],
            source_coordinate_id='qualified-active')
    with pytest.raises(MemoryError):
        coherent_bath_correlation(dynamics, provider, [[0.]], [1.], [1.], [0., 1.],
            source_coordinate_id='qualified-active', maximum_workspace_bytes=1)


@pytest.mark.parametrize('degree', [0, 8])
def test_sparse_source_amplitude_matches_independent_joint_hermite(degree):
    from matrix_trinity.gaussian_source_polynomial import GaussianSourceAmplitude
    from matrix_trinity.gaussian_hermite import hermite_recurrence_plan, hermite_coefficients
    rows = np.array([[i,j] for i in range(degree+1) for j in range(degree+1-i)])
    rng = np.random.default_rng(987)
    c = rng.normal(size=len(rows))+1j*rng.normal(size=len(rows))
    c /= np.linalg.norm(c)
    basis = np.array([[8],[0],[3]])
    matrix = rng.normal(size=(3,3))*.1+1j*rng.normal(size=(3,3))*.03
    matrix = (matrix+matrix.T)/2
    linear = rng.normal(size=3)*.3+1j*rng.normal(size=3)*.2
    amplitude = GaussianSourceAmplitude(rows,c,basis,
        maximum_integrals=200000,maximum_workspace_bytes=256*1024**2)
    words = np.column_stack([np.tile(rows,(len(basis),1)),np.repeat(basis,len(rows),axis=0)])
    plan = hermite_recurrence_plan(words,0,200000)
    expected = hermite_coefficients(matrix,linear,.8+.2j,plan).reshape(len(basis),len(rows))@c
    np.testing.assert_allclose(amplitude.evaluate(matrix,linear,.8+.2j),expected,rtol=2e-11,atol=2e-13)
    assert amplitude.diagnostics['gaussian_lowering_closure_size']==9


def test_empty_coherent_bath_and_node_batch_weight_identity():
    from scipy.sparse import diags
    from matrix_trinity.quantum_dynamics import QuantumDynamics
    from matrix_trinity.gaussian_partial_trace import GaussianBathKernel
    model, initial, *_ = fixture()
    basis = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
    provider = GaussianCoherentBathPackets(model,initial,basis,[0,1,2],kind='absorption')
    kernel = GaussianBathKernel(model,initial,basis,[0,1,2],kind='absorption')
    dynamics = QuantumDynamics(diags([100.,200.,300.,400.],format='dia'),
        energy_bounds_cm=(100.,400.),coordinate_id='full')
    times = np.array([0.,13.,41.,119.])
    nodes = np.empty((7,0)); weights = np.arange(1.,8.)/28
    actual = coherent_bath_correlation(dynamics,provider,nodes,weights,[2e-4],times,
        source_coordinate_id='full',maximum_workspace_bytes=20000)
    expected = native_gaussian_bath_correlation(dynamics,kernel,[2e-4],times,
        source_coordinate_id='full')
    np.testing.assert_allclose(actual['values'],expected['values'],rtol=3e-12,atol=2e-20)
    np.testing.assert_allclose(actual['node_correlations']@weights*4e-8,
                               actual['values'][:,0],rtol=3e-12,atol=2e-20)


@pytest.mark.parametrize('embedding', [False, True])
def test_positive_filtered_estimator_matches_explicit_fgr_and_both_time_branches(embedding):
    from scipy.sparse import diags
    from matrix_trinity.quantum_dynamics import QuantumDynamics
    from matrix_trinity.vibronic_rates import coherent_bath_filtered_rate, GOLDEN_RULE_FACTOR
    model,initial,kernel,_,h,packets,bath_energies=fixture((2,0),embedding)
    energies,vectors=np.linalg.eigh(h)
    mapping=vectors if kernel.embedding is None else kernel.embedding@vectors
    provider=GaussianCoherentBathPackets(model,initial,
        np.array([[0,0],[1,0],[0,1],[1,1]]),[2,0],kind='absorption',embedding=mapping)
    dynamics=QuantumDynamics(diags(energies,format='dia'),
        energy_bounds_cm=(float(energies[0]),float(energies[-1])),coordinate_id='filtered')
    nodes,weights=quadrature(1,10)
    coupling=np.array([2e-4,1e-4j]);sigma=1000.
    actual=coherent_bath_filtered_rate(dynamics,provider,nodes,weights,coupling,np.arange(65)*2.,
        source_coordinate_id='filtered',gaussian_sigma_cm=sigma)
    gaps=energies[:,None]+bath_energies[None,:]-kernel.initial_energy_cm
    expected=GOLDEN_RULE_FACTOR*sum(abs(coupling)**2)*np.sum(abs(vectors.conj().T@packets)**2
        *np.exp(-.5*(gaps/sigma)**2)/(sigma*np.sqrt(2*np.pi)))
    np.testing.assert_allclose(actual['rate_s_1'],expected,rtol=3e-9,atol=.01)
    assert np.all(actual['node_rates_s_1']>=0)
    assert actual['diagnostics']['negative_time_branch_included']
    # A missing or conjugated time branch fails for this complex source.
    np.testing.assert_allclose(weights@actual['node_rates_s_1'],actual['rate_s_1'],rtol=1e-14)


def test_positive_filter_independent_replicas_share_only_immutable_arrays():
    from concurrent.futures import ThreadPoolExecutor
    from copy import copy
    from scipy.sparse import diags
    from matrix_trinity.quantum_dynamics import QuantumDynamics
    from matrix_trinity.vibronic_rates import coherent_bath_filtered_rate
    model,initial,kernel,_,h,*_=fixture((2,0),True)
    energies,vectors=np.linalg.eigh(h)
    provider=GaussianCoherentBathPackets(model,initial,
        np.array([[0,0],[1,0],[0,1],[1,1]]),[2,0],kind='absorption',
        embedding=kernel.embedding@vectors)
    dynamics=QuantumDynamics(diags(energies,format='dia'),
        energy_bounds_cm=(float(energies[0]),float(energies[-1])),coordinate_id='replicated')
    rng=np.random.default_rng(13)
    nodes=(rng.normal(size=(4,2,1))+1j*rng.normal(size=(4,2,1)))/np.sqrt(2)
    def evaluate(index):
        owner=copy(provider);owner.diagnostics=dict(provider.diagnostics)
        return coherent_bath_filtered_rate(dynamics,owner,nodes[index],[.5,.5],[2e-4],np.arange(65)*2.,
            source_coordinate_id='replicated',gaussian_sigma_cm=1000.)['node_rates_s_1']
    serial=np.array([evaluate(i) for i in range(4)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent=np.array(list(pool.map(evaluate,range(4))))
    np.testing.assert_array_equal(concurrent,serial)
