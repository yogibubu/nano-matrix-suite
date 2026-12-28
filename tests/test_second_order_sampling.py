"""Keep complete lower orders exact while sampling coherent second-order terms."""
import numpy as np
import pytest
from scipy.sparse import eye
from matrix_trinity.cascade_sampling import validate_completed_source,independent_packet_rates


def test_second_order_samples_preserve_lower_order_interference_and_cold_control():
    C=eye(7,dtype=complex,format='csc');e=np.arange(7)*500.
    pairs=np.c_[np.arange(6),np.full(6,6)]
    rng=np.random.default_rng(933);orders=rng.normal(size=(6,3,6))+1j*rng.normal(size=(6,3,6))
    full=orders.sum(axis=1).conjugate();gaps=e[6]-e[:6]
    truth=independent_packet_rates(full,np.zeros_like(full),np.zeros_like(full),gaps)
    capture=[]
    result=validate_completed_source(C,e,6,[(pairs,orders)],truth,sample_second_order=True,
        seed=2,replicas=4,draws_per_replica=1,estimate_observer=capture.append)
    assert result['sampled_order']==2 and result['exact_lower_order_pairs']==6
    assert result['control_pairs']==1 and not result['exact_completion']
    np.testing.assert_allclose(capture[0]['positive_rates'][:,0],truth[:,0],rtol=1e-14)
    assert np.any(abs(capture[0]['positive_rates'][:,1:]-truth[:,1:])>1e-6)
    assert np.all(capture[0]['positive_rates']>=0)
    with pytest.raises(ValueError,match='separate coherent'):
        validate_completed_source(C,e,6,[(pairs,orders.sum(axis=1))],truth,sample_second_order=True)


def test_second_order_union_completes_exactly_and_even_parity_requires_no_query():
    C=eye(5,dtype=complex,format='csc');e=np.arange(5)*700.
    states=np.array([[0,0,0],[1,0,0],[0,1,1],[0,1,0],[1,1,1]])
    pairs=np.c_[np.arange(4),np.full(4,4)]
    orders=np.arange(72,dtype=float).reshape(4,3,6)/100
    orders[[1,3],2]=0 # even occupation parity: exact second-order zeros
    full=orders.sum(axis=1).astype(complex);gaps=e[4]-e[:4]
    truth=independent_packet_rates(full,np.zeros_like(full),np.zeros_like(full),gaps)
    result=validate_completed_source(C,e,4,[(pairs,orders)],truth,sample_second_order=True,
        control_states=states,replicas=4,draws_per_replica=16,sampling_scheme='stratified')
    assert result['control_pairs']==3 and result['unique_withheld_moments_queried']==1
    assert result['exact_completion'] and result['qualified']


def test_shift_control_reads_only_representatives_and_preserves_ladder_normalization():
    from matrix_trinity.cascade_sampling import _shift_second_order_control
    states=np.array([[1,0,0,0],[0,1,1,0],[1,0,0,1],[0,1,1,1],[2,0,0,0],[1,1,1,0]])
    first=np.array([0,2,4]);second=np.array([1,3,5]);values=np.arange(18).reshape(3,6)+1j
    predicted,calibration=_shift_second_order_control(states,first,second,values,np.ones(3,bool))
    np.testing.assert_array_equal(calibration,[0])
    np.testing.assert_allclose(predicted,values[0]*np.array([1.,1.,np.sqrt(2.)])[:,None])
    changed=values.copy();changed[1:]*=1e6
    other,indices=_shift_second_order_control(states,first,second,changed,np.ones(3,bool))
    np.testing.assert_array_equal(other,predicted)


def test_shift_control_reuses_an_available_representative_before_requesting_new_values():
    from matrix_trinity.cascade_sampling import _shift_second_order_control
    states=np.array([[1,0,0,0],[0,1,1,0],[1,0,0,1],[0,1,1,1]])
    values=np.array([[0.]*6,[2.]*6])
    predicted,calibration=_shift_second_order_control(states,np.array([0,2]),np.array([1,3]),values,np.ones(2,bool),preferred=np.array([False,True]))
    np.testing.assert_array_equal(calibration,[1]);np.testing.assert_allclose(predicted,2.)
