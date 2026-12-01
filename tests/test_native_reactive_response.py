from types import SimpleNamespace
import numpy as np
import pytest
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_chem.primitive_coordinates import Primitive
from matrix_architect import build_native_reference_seed
from matrix_architect.native_pic_field import FrozenNativeNonbonded
from matrix_architect.native_reactive_response import NativeReactiveResponseBasis,harmonic_response_scales
from matrix_architect.reactive_bond_order import ReactiveBondOrderFunctions


def fixture():
    xyz=np.array([[0.,0,0],[1.2,.1,0],[1.9,1.1,.1],[2.8,1.3,.9]])
    primitives=(Primitive('bond',(0,1)),Primitive('bond',(1,2)),Primitive('bond',(2,3)),
        Primitive('angle',(0,1,2)),Primitive('angle',(1,2,3)),Primitive('dihedral',(0,1,2,3)))
    priors={p.atoms:SimpleNamespace(d_e_hartree=.2,r0_angstrom=float(np.linalg.norm(xyz[p.atoms[0]]-xyz[p.atoms[1]])),alpha_per_angstrom=2.,source='test')
        for p in primitives if p.kind=='bond'}
    nb=FrozenNativeNonbonded((1,6,8,1),((1,2),(2,3),(3,4)),np.zeros(4),dict(electrostatic=False,uff_vdw=False),'TEST')
    return xyz,build_native_reference_seed(primitives,xyz,priors,nb)


@pytest.mark.parametrize('use_window',[False,True])
def test_native_periodic_and_windowed_response_jets(use_window):
    xyz,parent=fixture();reactive=ReactiveBondOrderFunctions(4,(0,1),(0,2),(1.2,1.5),(4.,6.))
    support=(lambda i,x:reactive.overlap(x)) if use_window else None
    basis=NativeReactiveResponseBasis(parent,xyz,support=support)
    np.testing.assert_allclose(basis.design(xyz)[0],0.,atol=1e-15)
    displaced=xyz+np.array([[.01,.02,0],[0,.01,.02],[.02,-.01,.01],[-.01,.02,0]])
    e,g,h=basis.design(displaced);step=1e-5
    for i,delta in enumerate(np.eye(12)*step):
        ep,gp,_=basis.design(displaced+delta.reshape(4,3));em,gm,_=basis.design(displaced-delta.reshape(4,3))
        np.testing.assert_allclose(g[i],(ep-em)/(2*step)*BOHR_TO_ANGSTROM,atol=1e-8)
        np.testing.assert_allclose(h[:,i],(gp-gm)/(2*step)*BOHR_TO_ANGSTROM,atol=2e-7)


def test_periodic_even_term_distinguishes_half_rotation():
    xyz,parent=fixture();basis=NativeReactiveResponseBasis(parent,xyz)
    axis=xyz[2]-xyz[1];axis/=np.linalg.norm(axis)
    rotated=xyz.copy();v=xyz[3]-xyz[2];rotated[3]=xyz[2]-v+2*(axis@v)*axis
    values=basis.design(rotated)[0]
    odd=basis.labels.index('dihedral:(0, 1, 2, 3):sin^1:n=1')
    even=basis.labels.index('dihedral:(0, 1, 2, 3):one_minus_cos^1:n=1')
    assert abs(values[odd])<1e-12
    assert values[even]==pytest.approx(2.,abs=1e-12)


def test_even_function_harmonic_normalization_and_validation():
    first=np.array([[1.,0.],[0.,0.]])
    second=np.zeros((2,2,2));second[0,0,1]=2.
    scales=harmonic_response_scales(first,second)
    np.testing.assert_allclose(scales,[np.sqrt(.5),np.sqrt(.75)])
    with pytest.raises(ValueError):harmonic_response_scales(first,np.zeros((3,3,2)))
