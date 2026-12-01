"""General selection, marginal and persistent-overlap qualification."""
import numpy as np
import pytest
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, harmonic_gaussian_generator
from matrix_trinity.vibronic_selection import (PackedHermiteCache,
    gaussian_pair_marginal, _pair_density_coefficients)
from matrix_trinity.vibronic_ti import _integral_dag, harmonic_vibronic_ti


def model(n, shift=.6):
    return HarmonicVibronicModel(np.full(n, 500.), np.full(n, 500.), np.eye(n),
        np.full(n, shift), 20000., [1., 0., 0.], np.zeros((3, n)))


def test_persistent_packed_cache_matches_reference_dag():
    rng = np.random.default_rng(762)
    m = HarmonicVibronicModel([300., 600., 900.], [350., 550., 850.],
        np.linalg.qr(rng.normal(size=(3, 3)))[0], [.4, -.7, 1.1], 20000.,
        [1., .2j, .1], rng.normal(size=(3, 3))*.05)
    g = harmonic_gaussian_generator(m)
    states = rng.integers(0, 3, (40, 6))
    reference_ids, reference_values = _integral_dag(states, g['matrix'], g['linear'],
        g['ht_linear'], 100000, np.exp(g['log_ground']))
    cache = PackedHermiteCache(g, g['ht_linear'], 100000, 4)
    for start, stop in [(0, 15), (15, 40)]:
        ids, exhausted = cache.evaluate(states[start:stop])
        assert not exhausted
        mask = ids >= 0
        np.testing.assert_allclose(cache.values[ids[mask]], reference_values[reference_ids[start:stop][mask]], atol=3e-17)
    size = cache.count
    cache.evaluate(states)
    assert cache.count == size


def test_pair_fft_coefficients_match_four_dimensional_hermite():
    vx = np.array([[1.1, .1], [.1, .8]])
    vp = np.array([[.6, -.03], [-.03, .7]])
    mean = np.array([.7, .2])
    ix = np.linalg.inv(vx+.5*np.eye(2)); ip = np.linalg.inv(vp+.5*np.eye(2))
    a = .5*(ip-ix); b = np.eye(2)-.5*(ip+ix)
    vacuum = np.exp(-.5*mean@ix@mean)/np.sqrt(np.linalg.det(vx+.5*np.eye(2))*np.linalg.det(vp+.5*np.eye(2)))
    reference = _pair_density_coefficients(np.block([[a,b],[b,a]]), np.tile(ix@mean/np.sqrt(2),2), vacuum,20,20)
    actual = gaussian_pair_marginal(vx,vp,mean,20,20)
    np.testing.assert_allclose(actual, reference, atol=8e-15, rtol=2e-6)


def test_pure_pair_poisson_and_thermal_twin_limits():
    from scipy.special import factorial
    mean = np.array([1.2,-.6]); p = gaussian_pair_marginal(.5*np.eye(2),.5*np.eye(2),mean,18,18)
    occupation = mean*mean/2
    expected = np.exp(-occupation[:,None])*occupation[:,None]**np.arange(19)/factorial(np.arange(19))
    np.testing.assert_allclose(p, expected[0,:,None]*expected[1,None,:], atol=3e-16)
    q = .4; c=(1+q)/(2*(1-q)); off=np.sqrt(q)/(1-q)
    vx=np.array([[c,off],[off,c]]); vp=np.array([[c,-off],[-off,c]])
    p=gaussian_pair_marginal(vx,vp,np.zeros(2),20,20)
    np.testing.assert_allclose(p,np.diag((1-q)*q**np.arange(21)),atol=3e-16)


def test_high_classes_exact_sum_rule_and_column_output():
    m=model(10,.8)
    r=harmonic_vibronic_ti(m,selection='adaptive',maximum_states=60000,
        maximum_transitions=60000,maximum_integrals=300000,target_fraction=.99,line_format='columns',workers=2)
    assert r['diagnostics']['converged']
    assert r['diagnostics']['maximum_class_evaluated'] > 2
    c=r['line_columns']; n=c['final_quanta']; mean=.8**2/2
    from scipy.special import gammaln
    expected=np.exp(-10*mean+(n*np.log(mean)-gammaln(n+1)).sum(axis=1))
    np.testing.assert_allclose(c['weighted_strength_au2'],expected,atol=1e-16)
    assert r['diagnostics']['omitted_strength_bound_au2'] <= .01
    assert len(np.unique(n,axis=0)) == len(n)


def test_budget_exhaustion_never_claims_completeness():
    r=harmonic_vibronic_ti(model(8,1.),selection='adaptive',maximum_states=10,
        maximum_transitions=10,target_fraction=.999,workers=1)
    assert not r['diagnostics']['converged']
    assert r['diagnostics']['transition_budget_exhausted']
    assert r['diagnostics']['reported_strength_au2'] < .999


@pytest.mark.parametrize('workers',[1,2])
def test_adaptive_thermal_and_complex_ht_match_exhaustive(workers):
    m=HarmonicVibronicModel([500.],[650.],[[1.]],[.4],20000.,[1.,.3j,0.],[[.1j],[.2],[0.]],
        transition_momentum_dimensionless_au=[[.2],[.1j],[0.]])
    for kind in ('absorption','emission'):
        options=dict(temperature_K=200.,kind=kind,maximum_initial_quanta=12,
            maximum_final_quanta=16,maximum_class=1,maximum_states=5000,
            maximum_transitions=5000,maximum_integrals=5000,target_fraction=1.,workers=workers)
        a=harmonic_vibronic_ti(m,selection='adaptive',**options)
        b=harmonic_vibronic_ti(m,**options)
        aa={(tuple(x['initial_quanta']),tuple(x['final_quanta'])):x['weighted_strength_au2'] for x in a['lines']}
        bb={(tuple(x['initial_quanta']),tuple(x['final_quanta'])):x['weighted_strength_au2'] for x in b['lines']}
        assert aa.keys() <= bb.keys()
        assert abs(sum(aa.values())-sum(bb.values())) < 1e-10
        np.testing.assert_allclose(list(aa.values()),[bb[k] for k in aa],atol=2e-15)


def test_conditional_tree_exhaustive_order_uniqueness_and_map_completion():
    from matrix_trinity.vibronic_selection import ConditionalOccupationTree
    m=HarmonicVibronicModel([100.,150.],[120.,180.],[[.9,-.4],[.4,.9]],[.8,-.3],20000.,[1,0,0],np.zeros((3,2)))
    tree=ConditionalOccupationTree(m,200.,2,81,qi=4,qf=4,maximum_class=2)
    states=np.vstack([tree.batch(7) for _ in range(12)])
    assert len(states)==len(np.unique(states,axis=0))==81
    probabilities=[]
    for state in states:
        physical=state[tree.original]
        cost=0.
        for axis,value in enumerate(physical):
            p=0 if tree.parents[axis]<0 else physical[tree.parents[axis]]
            rank=np.flatnonzero(tree.values[axis,p]==value)[0]
            cost+=tree.costs[axis,p,rank]
        probabilities.append(cost)
    np.testing.assert_allclose(probabilities,np.sort(probabilities),atol=3e-14)


def test_hash_collisions_compare_every_packed_word():
    from matrix_trinity.vibronic_selection import _packed_find
    keys=np.zeros((4,3),np.uint64);slots=np.full(4,-1,np.int64)
    examples=[];bucket=None
    for k in range(1,100):
        key=np.array([0,0,k],np.uint64)
        _,slot=_packed_find(key,keys,slots)
        if bucket is None:bucket=slot
        if slot==bucket:examples.append(key)
        if len(examples)==3:break
    assert len(examples)==3
    for index,key in enumerate(examples):
        found,slot=_packed_find(key,keys,slots)
        assert found==-1
        keys[index]=key;slots[slot]=index
    for index,key in enumerate(examples):
        found,_=_packed_find(key,keys,slots)
        assert found==index


def test_key_overflow_and_cache_budget_fail_closed():
    m=model(2);g=harmonic_gaussian_generator(m)
    cache=PackedHermiteCache(g,g['ht_linear'],2,4)
    with pytest.raises(ValueError,match='bounds'):cache.evaluate(np.array([[0,0,0,8]]))
    ids,exhausted=cache.evaluate(np.array([[0,0,2,2]]))
    assert exhausted and len(ids)==0 and cache.count==2
