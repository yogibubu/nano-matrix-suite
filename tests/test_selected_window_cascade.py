"""Transport amplitudes coherently before constructing downward rates."""
import importlib.util
from pathlib import Path

import numpy as np

spec=importlib.util.spec_from_file_location('selected_cascade',
    Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks/run_selected_window_cascade.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_root_validity_allows_roundoff_but_rejects_nonorthogonal_states():
    import pytest
    c=np.eye(3,dtype=complex);c[0,1]=3e-10
    before=c.copy()
    assert module.check_root_orthogonality(c)==3e-10
    np.testing.assert_array_equal(c,before)
    c[0,1]=3e-5
    with pytest.raises(ValueError,match='not orthonormal'):module.check_root_orthogonality(c)
    c[0,1]=np.nan
    with pytest.raises(ValueError,match='not orthonormal'):module.check_root_orthogonality(c)


def test_coherent_cancellation_is_retained_and_upward_rates_vanish():
    c=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
    d=np.zeros((6,2,2),complex)
    d[0]=np.array([[0.,1.],[1.,0.]])
    d[3]=np.diag([1.,-1.])
    energy=np.array([0.,2.])
    rates=module.projected_rates(energy,c,d)
    assert rates[0,0,1]<1e-30
    assert rates[1,0,1]>0
    np.testing.assert_array_equal(rates[:,1,0],0.)
    phases=np.exp(1j*np.array([.2,-.7]))
    phased=module.projected_rates(energy,c*phases[None,:],d)
    np.testing.assert_allclose(phased,rates,atol=1e-30,rtol=1e-13)


def test_fixed_partition_retains_finite_terms_and_still_rejects_poles():
    from itertools import permutations
    import pytest
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from matrix_trinity.native_resonant_property import NativeResonantProperty, _field_value
    def evaluate(detuning, limit):
        w=np.array([1000.,3000.+detuning]);f3=np.zeros((2,)*3);f4=np.zeros((2,)*4)
        for p in set(permutations((0,0,0,1))):f4[p]=.8
        field=PairReducedField(w,f3,f4,np.zeros_like(f3),np.zeros_like(f4),
            {(1,1):frozenset(((1,1),))})
        provider=NativeResonantProperty(field,np.ones((1,2)),np.zeros((1,2,2)),
            np.zeros((1,2,2,2)),support_wave_limit=limit)
        return _field_value(10,np.array([1,1]),np.array([3,-1]),provider.data,
            np.zeros(1,np.int64),10**9,provider._field_cache())
    with pytest.raises(ValueError,match='resonant support required'):
        evaluate(.04,.3)
    finite=evaluate(.04,np.inf)
    assert np.isfinite(finite) and abs(finite)>.3
    # A finite guard above the coefficient gives the identical primitive;
    # disabling that diagnostic does not truncate or damp the operator.
    np.testing.assert_allclose(evaluate(.04,abs(finite)*2),finite,rtol=0,atol=0)
    with pytest.raises(ValueError,match='unresolved native resonant property denominator'):
        evaluate(0.,np.inf)


def test_observable_comparison_includes_weak_hot_channels_and_shapes():
    spec=importlib.util.spec_from_file_location('selected_compare',
        Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks/compare_selected_window_cascades.py')
    compare=importlib.util.module_from_spec(spec);spec.loader.exec_module(compare)
    rates=np.zeros((2,3,3));rates[:,0,1]=1.;rates[:,0,2]=1.;rates[:,1,2]=1.
    x=dict(energies_cm=np.arange(3.),initial_population=np.array([0.,0.,1.]),
        grid_cm=np.arange(2.),rates_s_inverse=rates,photon_profiles=np.ones((2,2)))
    same=compare.compare_arrays(x,x)
    assert all(r['photon_profile_tv']==0 and r['maximum_branching_tv']==0 for r in same['models'])
    y={**x,'rates_s_inverse':rates.copy(),'photon_profiles':np.array([[3.,1.],[1.,1.]])}
    y['rates_s_inverse'][0,1,2]=3.
    changed=compare.compare_arrays(x,y)['models'][0]
    assert changed['photon_profile_tv']==.25
    assert changed['maximum_branching_tv']==.25
    assert changed['hot_rates']['relative_l1']==2/3



def test_disabled_auxiliary_guard_cannot_certify_a_guarded_archive():
    import pytest
    guarded=dict(support_wave_limit=.3)
    fixed=dict(support_wave_limit=None,virtual_support_policy='fixed-reference')
    module.validate_support_reuse(guarded,'guarded')
    module.validate_support_reuse(guarded,'fixed-reference')
    module.validate_support_reuse(fixed,'fixed-reference')
    with pytest.raises(ValueError,match='guarded re-evaluation'):
        module.validate_support_reuse(fixed,'guarded')



def test_relocated_native_implementation_requires_identical_bytes():
    import pytest
    previous={'/old/native_resonant_property.py':'native','/same/field.npz':'field'}
    module.validate_reused_science(previous,Path('/new/native_resonant_property.py'),'native')
    with pytest.raises(ValueError,match='different scientific inputs'):
        module.validate_reused_science(previous,Path('/new/native_resonant_property.py'),'changed')
    with pytest.raises(ValueError,match='different scientific inputs'):
        module.validate_reused_science(previous,Path('/new/field.npz'),'field')
