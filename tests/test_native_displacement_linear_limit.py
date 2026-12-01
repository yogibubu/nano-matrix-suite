"""Only selected native primitives may constrain linear-limit regularity."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_smith.models import GICDefinition,GICPrimitive,FrozenGIC
from matrix_smith.native_displacement import NativeInternalDisplacement


def definition():
    x=np.array([[0.,0.,-1.],[0.,0.,0.],[.02,0.,1.],[1.,1.,.2]])
    primitives=tuple(GICPrimitive('L'+str(i),'bend'+str(i),'LINEAR_BEND','L',(1,2,3),mode=-i,ref_atoms=(4,)) for i in [1,2])
    primitives+=(GICPrimitive('A','unused angle','BEND','A',(1,2,3)),GICPrimitive('D','unused torsion','TORSION','D',(4,1,2,3)))
    gics=tuple(FrozenGIC('G'+str(i),'bend'+str(i),'LINEAR_BEND','A','L'+str(i),'',coefficients=(('L'+str(i),1.),('A',0.))) for i in [1,2])
    return GICDefinition('test','C1',False,2,2,4,tuple(map(tuple,x)),primitives,gics),x


@pytest.mark.parametrize('offset',[-.01,0.,.01])
def test_unselected_singular_candidates_do_not_enter_native_twojet(offset):
    d,x=definition();native=NativeInternalDisplacement(d,x)
    reduced=replace(d,primitives=d.primitives[:2]);reference=NativeInternalDisplacement(reduced,x)
    x=x.copy();x[2,0]=offset
    result=native.value(x)
    assert len(native.primitives)==2
    for value,expected in zip(result,reference.value(x)):
        assert np.all(np.isfinite(value));np.testing.assert_allclose(value,expected,atol=1e-13)
    assert np.linalg.matrix_rank(result[1])==2
    step=2e-5
    for i in range(x.size):
        delta=np.zeros_like(x);delta.ravel()[i]=step
        plus=native.value(x+delta);minus=native.value(x-delta)
        np.testing.assert_allclose(result[1][i],(plus[0]-minus[0])/(2*step),atol=2e-8)
        np.testing.assert_allclose(result[2][:,i,:],(plus[1]-minus[1])/(2*step),atol=2e-7)


def test_selected_primitive_fallback_without_explicit_coefficients():
    d,x=definition();d=replace(d,gics=(replace(d.gics[0],coefficients=()),))
    native=NativeInternalDisplacement(d,x)
    assert len(native.primitives)==1
    assert native.value(x)[0].shape==(1,)
