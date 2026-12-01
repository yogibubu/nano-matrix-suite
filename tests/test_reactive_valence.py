import numpy as np
import pytest
from matrix_architect import ValenceConnectivity,ValenceExchangeCoupling
from matrix_chem import BOHR_TO_ANGSTROM


def model(reverse=False):
    states=(ValenceConnectivity(3,((0,1),)),ValenceConnectivity(3,((1,2),)))
    if reverse:states=states[::-1]
    return ValenceExchangeCoupling(states,[[0,.02],[.02,0]],{(0,1):1.3,(1,2):1.3},{(0,1):3.,(1,2):4.})


def test_includes_forming_and_cleaving_bonds_and_reverses_identically():
    field=model();assert field.reactive_bonds==((0,1),(1,2))
    xyz=np.array([[0.,0,0],[1.2,.1,0],[2.5,0,.1]])
    a,b=field(xyz),model(True)(xyz)
    for name in ('matrix','gradient','hessian'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))


def test_exact_cartesian_gradient_and_hessian():
    field=model();xyz=np.array([[0.,0,0],[1.2,.1,0],[2.5,0,.1]]);point=field(xyz);step=1e-5
    for i,e in enumerate(np.eye(9)*step):
        plus,minus=field(xyz+e.reshape(3,3)),field(xyz-e.reshape(3,3))
        np.testing.assert_allclose(point.gradient[:,:,i],(plus.matrix-minus.matrix)/(2*step)*BOHR_TO_ANGSTROM,atol=1e-11)
        np.testing.assert_allclose(point.hessian[:,:,:,i],(plus.gradient-minus.gradient)/(2*step)*BOHR_TO_ANGSTROM,atol=1e-10)
    np.testing.assert_allclose(point.gradient.reshape(2,2,3,3).sum(axis=2),0.,atol=1e-15)


@pytest.mark.parametrize('coordinates',[
    [[0,0,0],[1,0,0],[30,0,0]],
    [[-30,0,0],[0,0,0],[1,0,0]],
    [[-30,0,0],[0,0,0],[30,0,0]],
])
def test_coupling_vanishes_in_both_channels_and_complete_dissociation(coordinates):
    p=model()(np.asarray(coordinates,float))
    assert np.max(abs(p.matrix))<1e-35
    assert np.max(abs(p.gradient))<1e-35
    assert np.max(abs(p.hessian))<1e-35


def test_bond_formation_activates_coupling_without_damping_compression():
    field=model();values=[]
    for distance in (10.,2.,1.3,.8):
        x=np.array([[-1.,0,0],[0.,0,0],[distance,0,0]])
        values.append(field(x).matrix[0,1])
    assert np.all(np.diff(values)>0)


def test_missing_forming_bond_parameters_rejected():
    with pytest.raises(ValueError,match='every forming and breaking bond'):
        ValenceExchangeCoupling(model().states,[[0,.02],[.02,0]],{(0,1):1.3},{(0,1):3.})


def test_new_valence_graph_generates_new_angle():
    initial=ValenceConnectivity(4,((0,1),(2,3)))
    final=ValenceConnectivity(4,((1,2),(2,3)))
    xyz=np.array([[0.,0,0],[1.,0,0],[2.,.1,0],[2.,1.,0]])
    before=initial.native_primitives(xyz,(1,6,8,1));after=final.native_primitives(xyz,(1,6,8,1))
    assert not any(p.kind=='angle' for p in before)
    assert any(p.kind=='angle' and p.atoms==(1,2,3) for p in after)
