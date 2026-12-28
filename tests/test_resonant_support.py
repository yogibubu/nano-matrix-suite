"""External resonance candidates, stable indices and guarded property poles."""
from itertools import permutations, product
import numpy as np
import pytest
from matrix_trinity.resonant_support import resonance_replacements,support_candidates,lower_closed_extension,append_reference_states


def test_external_support_matches_exhaustive_occupied_spectators():
    w=np.array([100.,700.,1400.04,2100.07])
    base=np.array([s for s in product(range(4),repeat=4) if sum(s)<=3 and np.dot(s,w)<=2600],np.int64)
    replacements=resonance_replacements(w,even_window_cm=100.,cubic_shifts=[(0,2,-1,0),(0,-2,1,0)])
    temporary,pairs,kinds=support_candidates(base,replacements,external_only=True)
    actual={(tuple(temporary[i]),tuple(temporary[j])) for i,j in pairs}
    expected=set()
    for a in base:
        for b in product(range(6),repeat=4):
            change=np.asarray(b)-a;left=np.maximum(change,0).sum();right=np.maximum(-change,0).sum()
            even=abs(change@w)<=100 and ((left,right) in ((1,1),(1,3),(3,1),(2,2)))
            cubic=tuple(change) in ((0,2,-1,0),(0,-2,1,0))
            if (even or cubic) and not np.any(np.all(base==b,axis=1)):expected.add((tuple(a),b))
    assert actual==expected
    assert any(sum(b)==4 for _,b in actual)
    assert set(kinds)<={'1-1','1-2','1-3','2-2'}


def test_lower_closure_and_append_preserve_old_reference():
    base=np.array([[0,0],[1,0],[0,1]])
    states=lower_closed_extension(base,[[3,1]],maximum_states=20)
    np.testing.assert_array_equal(states[:len(base)],base)
    for s in states:
        for mode in np.flatnonzero(s):
            t=s.copy();t[mode]-=1;assert np.any(np.all(states==t,axis=1))
    with pytest.raises(MemoryError):lower_closed_extension(base,[[3,1]],maximum_states=4)
    ref=dict(states=base,energies_cm=np.array([0.,1.,2.]),deperturbed_cm=np.array([0.,1.,2.]),
             frequencies_cm=np.array([1.,2.]),zero_point_cm=np.array(1.5),block_count=np.array(0))
    added=states[len(base):]@ref['frequencies_cm'];extended=append_reference_states(ref,states,added)
    np.testing.assert_array_equal(ref['states'],base)
    np.testing.assert_array_equal(extended['energies_cm'][:len(base)],ref['energies_cm'])
    from matrix_trinity.resonance_completion import merge_reference_blocks
    updated,report,_=merge_reference_blocks(extended,[[1,len(base),.2]])
    assert report['rediagonalized_states']==2
    for k in range(int(updated['block_count'])):
        ix=updated[f'indices_{k}'];h=updated[f'h_{k}'];c=updated[f'c_{k}']
        np.testing.assert_allclose(h@c,c*updated['energies_cm'][ix],atol=1e-12)


@pytest.mark.parametrize('metric',[False,True])
def test_missing_virtual_even_partner_is_blocked_then_matches_python_buffer(metric):
    from matrix_trinity.reduced_resonant_transitions import PairReducedField,PairReducedProperty
    from matrix_trinity.native_resonant_property import NativeResonantProperty,_field_value
    w=np.array([1000.,3000.04]);f3=np.zeros((2,)*3);f4=np.zeros((2,)*4)
    for p in set(permutations((0,0,0,1))):f4[p]=.8
    g1=np.zeros_like(f3);g2=np.zeros_like(f4)
    if metric:g2[0,0,0,1]=g2[0,0,1,0]=.03
    base=np.array([[0,0],[1,0],[2,0],[3,0],[0,1],[1,1]])
    mask={tuple(s):frozenset((tuple(s),)) for s in base}
    mask[(0,1)]=frozenset(((0,1),(3,0)));mask[(3,0)]=frozenset(((0,1),(3,0)))
    field=PairReducedField(w,f3,f4,g1,g2,mask)
    arrays=(np.array([[.1,.2],[.3,.1]]),np.zeros((2,2,2)),np.zeros((2,2,2,2)))
    old=NativeResonantProperty(field,*arrays)
    guarded=NativeResonantProperty(field,*arrays,support_wave_limit=.3)
    a=np.array([1,1]);b=np.array([3,0])
    with pytest.raises(ValueError) as exception:guarded.moments(a[None,:],b[None,:])
    message,n,shift,real,imag,gap=exception.value.args
    assert message=='resonant support required'
    counter=np.zeros(1,np.int64);memo=old._field_cache()
    numerator=sum(sign*_field_value(k,n,shift,old.data,counter,1000000000,memo) for k,sign in ((1,1),(8,1),(9,-1)))
    np.testing.assert_allclose(complex(real,imag),numerator,atol=1e-12)
    assert abs(numerator/gap)>.3
    mask[(1,1)]=frozenset(((1,1),(4,0)));mask[(4,0)]=frozenset(((1,1),(4,0)))
    complete=PairReducedField(w,f3,f4,g1,g2,mask)
    native=NativeResonantProperty(complete,*arrays,support_wave_limit=.3)
    control=PairReducedProperty(complete,*arrays)
    actual=native.moments(a[None,:],b[None,:])[0]
    np.testing.assert_allclose(actual,control.moment(tuple(a),tuple(b)),atol=2e-11,rtol=2e-11)
    np.testing.assert_array_equal(actual[:2],old.moments(a[None,:],b[None,:])[0,:2])


@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('detuning',[0.,.04])
@pytest.mark.parametrize('occupation_dtype',[np.int8,np.int64])
def test_support_guard_catches_either_endpoint_and_exact_pole(reverse,detuning,occupation_dtype):
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from matrix_trinity.native_resonant_property import NativeResonantProperty,_field_value
    w=np.array([1000.,3000.+detuning]);f3=np.zeros((2,)*3);f4=np.zeros((2,)*4)
    for p in set(permutations((0,0,0,1))):f4[p]=.8
    mask={(1,1):frozenset(((1,1),))}
    field=PairReducedField(w,f3,f4,np.zeros_like(f3),np.zeros_like(f4),mask)
    provider=NativeResonantProperty(field,np.ones((1,2)),np.zeros((1,2,2)),
                                    np.zeros((1,2,2,2)),support_wave_limit=.3)
    n=np.array([4,0] if reverse else [1,1],dtype=occupation_dtype)
    target=np.array([1,1] if reverse else [4,0],dtype=occupation_dtype)
    with pytest.raises(ValueError) as error:
        _field_value(10,n,target-n,provider.data,np.zeros(1,np.int64),1000000000,provider._field_cache())
    assert error.value.args[0]=='resonant support required'
    np.testing.assert_array_equal(error.value.args[1],n)
    np.testing.assert_array_equal(error.value.args[2],target-n)
    np.testing.assert_allclose(error.value.args[-1],-(target-n)@w,atol=1e-12)


def test_singleton_catalog_entries_are_not_missing_virtual_states():
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from matrix_trinity.native_resonant_property import NativeResonantProperty,_field_value
    w=np.array([1000.,3000.04]);f3=np.zeros((2,)*3);f4=np.zeros((2,)*4)
    for p in set(permutations((0,0,0,1))):f4[p]=.8
    mask={state:frozenset((state,)) for state in ((1,1),(4,0))}
    field=PairReducedField(w,f3,f4,np.zeros_like(f3),np.zeros_like(f4),mask)
    provider=NativeResonantProperty(field,np.ones((1,2)),np.zeros((1,2,2)),
                                    np.zeros((1,2,2,2)),support_wave_limit=.3)
    assert len(provider.data.mask_states)==2
    n=np.array([1,1]);shift=np.array([3,-1])
    value=_field_value(10,n,shift,provider.data,np.zeros(1,np.int64),1000000000,provider._field_cache())
    assert np.isfinite(value) and abs(value)>.3
