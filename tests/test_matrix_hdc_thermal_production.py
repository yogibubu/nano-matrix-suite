"""General signed X/Y convergence, REWL and frozen-measurement contracts."""
from itertools import product
import numpy as np
import pytest
from matrix_sentinel.quantum_thermal import certify_integer_thermal_domain,sample_integer_canonical_thermal
from matrix_sentinel.quantum_wang_landau import _energy_cm,_cubic_energy,_cubic_terms


def test_thermal_envelope_and_all_moment_tail_bounds_with_signed_xy():
    nu = np.array([100.,173.,270.]); x = np.array([[-2.,1.7,-.8],[1.7,-1.,-.4],[-.8,-.4,.3]])
    y = np.zeros((3,)*3); y[0,0,0] = -.1
    beta = np.array([.004,.01])
    d = certify_integer_thermal_domain(nu,x,inverse_temperatures=beta,max_total_quanta=10,y_tensor_cm=y)
    states = np.array([s for s in product(range(11),repeat=3) if sum(s)<=10]); total=states.sum(axis=1)
    e = np.array([_energy_cm(s,nu,x)+_cubic_energy(s,_cubic_terms(y)) for s in states])
    assert np.min(e-states@d.lower_envelope_cm) >= -1e-10
    for n in range(11):
        for k in range(3):
            exact = np.exp(-beta[:,None]*e[total>n])@(e[total>n]**k)
            assert np.all(exact <= d.moment_tail_bounds[:,n,k]+1e-10)
    n = d.selected_max_total_quanta
    assert np.all(d.partition_relative_tail_bounds[:,n]<=1e-4)
    assert np.all(d.mean_energy_tail_bounds_cm[:,n]<=.01)
    assert np.all(d.heat_capacity_tail_bounds_over_k[:,n]<=.001)


def test_canonical_xy_reference_matches_finite_exact_sum_and_repeats():
    nu=np.array([100.,173.]); x=np.array([[-2.,1.7],[1.7,-1.]])
    y=np.zeros((2,)*3);y[0,0,0]=-.1
    kwargs=dict(inverse_temperatures=[.01],max_total_quanta=6,y_tensor_cm=y,
        batches=16,samples_per_batch=20000,full_physical_domain=True,seed=17043)
    r=sample_integer_canonical_thermal(nu,x,**kwargs)
    states=np.array([s for s in product(range(7),repeat=2) if sum(s)<=6]);e=np.array([_energy_cm(s,nu,x)+_cubic_energy(s,_cubic_terms(y)) for s in states]);q=np.sum(np.exp(-.01*e))
    assert abs(r.partition_sums[0]-q) <= 4*r.partition_standard_error[0]
    repeated=sample_integer_canonical_thermal(nu,x,**kwargs)
    np.testing.assert_array_equal(r.batch_moments,repeated.batch_moments)
    assert r.diagnostics['maximum_importance_weight']<=1+1e-12
    failed=sample_integer_canonical_thermal(nu,x,**{**kwargs,'sampling_partition_relative_tolerance':1e-12})
    assert not failed.diagnostics['converged']


def test_thermal_domain_cap_validation_and_trinity_adapter():
    from matrix_trinity import HDCPolynomialEnergy,converge_hdc_thermal_domain
    m=HDCPolynomialEnergy(123.,np.array([100.]),np.array([[-20.]]))
    r=converge_hdc_thermal_domain(m,temperatures_K=(100.,),max_total_quanta=20,
         samples_per_batch=2000,batches=8,sampling_partition_relative_tolerance=.1,
         sampling_mean_energy_tolerance_cm=100.,sampling_heat_capacity_tolerance_over_k=1.)
    assert r['canonical'].domain.physical_max_total_quanta==3
    assert r['zero_point_counted_once']
    assert not r['physical_domain_is_dissociation_limit']
    with pytest.raises(ValueError):
        certify_integer_thermal_domain([100.],[[0.]],inverse_temperatures=[0.])
    with pytest.raises(ValueError):
        sample_integer_canonical_thermal([100.],[[0.]],inverse_temperatures=[.01],batches=True)


def test_rewl_frozen_measurement_and_complex_microcanonical_properties():
    from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
    nu=np.array([100.,173.]);x=np.array([[-2.,1.7],[1.7,-1.]])
    callbacks={'one':lambda s:np.ones(len(s)),'tensor':lambda s:np.stack((s,1j*s),axis=-1)}
    controls=dict(inverse_temperatures=[.01],max_total_quanta=6,energy_bins=24,window_bins=14,ladders=8,
        adaptation_steps=500000,measurement_steps=250000,target_log_modification_factor=.001,observables=callbacks)
    r=sample_integer_windowed_wang_landau(nu,x,**controls)
    assert r.diagnostics['adaptation_converged']
    assert r.diagnostics['frozen_bias_unchanged']
    assert not r.diagnostics['adaptive_observations_used']
    assert r.diagnostics['exchange_accepts'].sum()>0
    states=np.array([s for s in product(range(7),repeat=2) if sum(s)<=6]);e=np.array([_energy_cm(s,nu,x) for s in states]);exact=np.sum(np.exp(-.01*e))
    assert abs(r.partition_sums[0]-exact)<5*r.partition_standard_error[0]
    mask=r.microcanonical_properties['one']['sample_count']>0
    np.testing.assert_allclose(r.microcanonical_properties['one']['mean'][mask],1.)
    value=r.microcanonical_properties['tensor']['mean'][mask]
    np.testing.assert_allclose(value[:,:,1],1j*value[:,:,0])
    oldhist=r.checkpoint['production_hist'].copy()
    resumed=sample_integer_windowed_wang_landau(nu,x,**{**controls,'measurement_steps':500000,'resume':r.checkpoint})
    assert resumed.diagnostics['previous_measurement_steps']==250000
    np.testing.assert_array_equal(r.checkpoint['production_hist'],oldhist)
    assert np.sum(resumed.checkpoint['production_hist'])==2*np.sum(oldhist)
    with pytest.raises(ValueError,match='signature'):
        sample_integer_windowed_wang_landau(nu+1,x,**{**controls,'resume':r.checkpoint})


def test_rewl_budget_failure_never_measures_or_calls_observables():
    from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
    def never(s):raise AssertionError('adaptive observable contamination')
    r=sample_integer_windowed_wang_landau([100.],[[0.]],inverse_temperatures=[.01],max_total_quanta=4,
        energy_bins=5,ladders=2,adaptation_steps=1,measurement_steps=1000,observables={'forbidden':never})
    assert not r.diagnostics['converged']
    assert not r.diagnostics['measurement_complete']
    assert np.isnan(r.partition_sums).all()
    assert np.sum(r.checkpoint['production_hist'])==0
    assert r.microcanonical_properties=={}


def test_rewl_explicit_energy_cut_must_satisfy_the_thermal_bound():
    from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
    r=sample_integer_windowed_wang_landau([100.],[[0.]],inverse_temperatures=[.01],
        max_total_quanta=4,energy_bins=4,energy_max_cm=201.,ladders=2,
        adaptation_steps=1,measurement_steps=0)
    assert not r.diagnostics['energy_range_certified']
    assert not r.diagnostics['converged']
