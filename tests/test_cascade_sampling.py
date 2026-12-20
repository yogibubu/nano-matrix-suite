"""Enumerated independent sampling recovers coherent rates, including cancellation."""
from itertools import product
import numpy as np
import pytest
from matrix_trinity.cascade_sampling import independent_packet_rates,residual_packet


def test_cross_replica_expectation_is_exact_for_complex_interference():
    rng=np.random.default_rng(921)
    control=rng.normal(size=(3,6))+1j*rng.normal(size=(3,6))
    moments=rng.normal(size=(4,6))+1j*rng.normal(size=(4,6))
    rows=np.array([0,0,1,2]);coefficients=np.array([1j,2.,-.5j,-1.])
    probabilities=np.array([.1,.2,.3,.4]);gaps=np.array([100.,300.,900.])
    exact=np.zeros_like(control);np.add.at(exact,rows,coefficients[:,None]*moments)
    expected=independent_packet_rates(control,exact,exact,gaps)
    draws=[residual_packet(rows[k:k+1],coefficients[k:k+1],moments[k:k+1],probabilities[k:k+1],3) for k in range(4)]
    estimate=sum(probabilities[a]*probabilities[b]*independent_packet_rates(control,draws[a],draws[b],gaps) for a,b in product(range(4),repeat=2))
    np.testing.assert_allclose(estimate,expected,atol=1e-13,rtol=1e-13)
    # Squaring the same noisy replica has a strictly positive variance bias.
    biased=sum(probabilities[a]*independent_packet_rates(control,draws[a],draws[a],gaps) for a in range(4))
    assert np.all(biased>expected)


def test_known_draws_are_zero_residuals_and_not_removed_from_normalization():
    value=residual_packet(np.array([0,0]),np.ones(2),np.array([[0.]*6,[2.]*6]),np.array([.5,.5]),1)
    np.testing.assert_array_equal(value,np.full((1,6),2.))
    rates=independent_packet_rates(np.ones((1,6)),np.full((1,6),-3.),np.zeros((1,6)),[100.])
    assert np.all(rates<0)  # No silent positivity projection.


def test_invalid_or_mismatched_packets_are_rejected():
    with pytest.raises(ValueError):independent_packet_rates(np.ones((1,3)),np.ones((1,3)),np.ones((1,3)),[100.])
    with pytest.raises(ValueError):residual_packet(np.array([0]),[1.],np.ones((1,6)),[0.],1)


def test_pooled_estimator_equals_all_distinct_cross_replica_products():
    from matrix_trinity.cascade_sampling import pooled_independent_packet_rates
    rng=np.random.default_rng(516)
    control=rng.normal(size=(4,6))+1j*rng.normal(size=(4,6))
    draws=rng.normal(size=(5,4,6))+1j*rng.normal(size=(5,4,6))
    gaps=np.arange(1,5)*200.
    actual,leave_one=pooled_independent_packet_rates(control,draws,gaps)
    def explicit(rows):
        return np.mean([independent_packet_rates(control,a,b,gaps) for i,a in enumerate(rows) for j,b in enumerate(rows) if i!=j],axis=0)
    np.testing.assert_allclose(actual,explicit(draws),atol=1e-13,rtol=1e-13)
    for omitted in range(len(draws)):
        np.testing.assert_allclose(leave_one[omitted],explicit(np.delete(draws,omitted,axis=0)),atol=1e-13,rtol=1e-13)
    zero,replicas=pooled_independent_packet_rates(control,np.zeros_like(draws),gaps)
    np.testing.assert_array_equal(replicas,np.broadcast_to(zero,replicas.shape))


def test_stratified_independent_packets_recover_a_resolved_uniform_residual():
    from scipy.sparse import eye
    from matrix_trinity.cascade_sampling import validate_completed_source
    columns=eye(4,dtype=complex,format='csc');energies=np.array([0.,400.,1000.,3000.])
    pairs=np.array([[0,3],[1,3],[2,3]])
    values=np.array([[1.+2.j]*6,[2.-1.j]*6,[3.+1.j]*6])
    gaps=energies[3]-energies[:3]
    expected=independent_packet_rates(values.conjugate(),np.zeros_like(values),np.zeros_like(values),gaps)
    observed=[]
    report=validate_completed_source(columns,energies,3,[(pairs,values)],expected,
        seed=0,replicas=4,draws_per_replica=2,control_fraction=.01,sampling_scheme='stratified',estimate_observer=observed.append)
    assert report['qualified']
    assert report['exact_completion']
    assert report['control_pairs']==1 and report['withheld_pairs']==2
    assert report['unique_withheld_moments_queried']==2
    assert max(report['errors']['CH'])<1e-14
    assert max(report['errors']['all'])<1e-14
    assert not report['production_substitution']

    assert len(observed)==1
    np.testing.assert_allclose(observed[0]['positive_rates'],expected,rtol=1e-14)
    np.testing.assert_allclose(observed[0]['cross_rates'],expected,rtol=1e-14)
    assert np.all(observed[0]['positive_rates']>=0)


def test_diagnostic_positive_packet_keeps_its_variance_bias_visible():
    from scipy.sparse import eye
    from matrix_trinity.cascade_sampling import validate_completed_source
    columns=eye(7,dtype=complex,format='csc');energies=np.arange(7)*500.
    pairs=np.c_[np.arange(6),np.full(6,6)]
    values=np.arange(1,37).reshape(6,6)+1j
    gaps=energies[6]-energies[:6]
    expected=independent_packet_rates(values.conjugate(),np.zeros_like(values),np.zeros_like(values),gaps)
    observed=[]
    validate_completed_source(columns,energies,6,[(pairs,values)],expected,
        seed=0,replicas=4,draws_per_replica=1,control_fraction=.01,estimate_observer=observed.append)
    cross=observed[0]['cross_rates'];positive=observed[0]['positive_rates']
    assert np.all(positive>=0)
    assert np.all(positive-cross>=-1e-12*np.maximum(expected,1.))
    assert np.any(positive-cross>1e-8)
    np.testing.assert_allclose(positive[:,0],expected[:,0],rtol=1e-14)
    with pytest.raises(ValueError,match='Callable'):
        validate_completed_source(columns,energies,6,[(pairs,values)],expected,estimate_observer='invalid')



def test_ladder_control_retains_all_low_order_connections_without_unsigned_wrap():
    from matrix_trinity.cascade_sampling import ladder_control_mask
    states=np.array([[0,0,0,0,0],[1,1,1,0,0],[0,0,0,1,1],[1,0,0,1,0]],np.uint8)
    first=np.array([0,1,1]);second=np.array([1,2,3])
    np.testing.assert_array_equal(ladder_control_mask(states,first,second),[True,False,True])
    with pytest.raises(ValueError):ladder_control_mask(states,first,second,True)



def test_compressed_multiplicities_preserve_packet_normalization():
    rows=np.array([0,1,0]);coeff=np.array([1j,2.,3.]);moments=np.arange(18).reshape(3,6);p=np.array([.2,.3,.5])
    counts=np.array([2,1,4]);expanded=np.repeat(np.arange(3),counts)
    actual=residual_packet(rows,coeff,moments,p,2,multiplicities=counts)
    expected=residual_packet(rows[expanded],coeff[expanded],moments[expanded],p[expanded],2)
    np.testing.assert_allclose(actual,expected,rtol=1e-14,atol=1e-13)
    with pytest.raises(ValueError):residual_packet(rows,coeff,moments,p,2,multiplicities=[1,0,2])
