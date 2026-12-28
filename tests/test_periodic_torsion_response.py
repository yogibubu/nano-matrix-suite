import numpy as np
import pytest
from matrix_zaff.bonded import CenteredPeriodicTorsionCoordinate


def test_signed_torsion_response_is_periodic_and_has_analytic_derivatives():
    for n in (1,2,3):
        kernel=CenteredPeriodicTorsionCoordinate(.4,n)
        center=kernel.derivatives(.4)
        assert center.value==0 and center.first==1 and center.second==0
        phi=.8;h=1e-5;a=kernel.derivatives(phi);plus=kernel.derivatives(phi+h);minus=kernel.derivatives(phi-h)
        assert a.value==pytest.approx(kernel.derivatives(phi+2*np.pi/n).value)
        assert a.first==pytest.approx((plus.value-minus.value)/(2*h),abs=1e-9)
        assert a.second==pytest.approx((plus.first-minus.first)/(2*h),abs=1e-9)
        assert kernel.derivatives(.4+.1).value==pytest.approx(-kernel.derivatives(.4-.1).value)


def test_native_periodic_product_cartesian_derivatives_use_existing_chain_rule():
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_architect.native_product_response import NativeProductResponse
    from matrix_chem import BOHR_TO_ANGSTROM
    x=np.array([[0.,0.,0.],[1.5,0.,0.],[2.,1.4,0.],[3.4,1.7,.4]])
    model=compile_zaff_seed_model(['C']*4,x)
    response=NativeProductResponse(model,x,degree=3,maximum_primitive_order=3,
                                   include_torsional_primitives=True)
    torsions={i for i,p in enumerate(response.primitives) if p.kind=='dihedral'}
    assert torsions
    response.terms=[t for t in response.terms if any(i in torsions for i in t[0])][-3:]
    probe=x.copy();probe[3,2]+=.03
    direction=np.random.default_rng(17).normal(size=x.shape);direction/=np.linalg.norm(direction)
    e,g,h=response.evaluate(probe,hessian=True);step=1e-5
    ep,gp,_=response.evaluate(probe+step*direction);em,gm,_=response.evaluate(probe-step*direction)
    np.testing.assert_allclose((ep-em)/(2*step)*BOHR_TO_ANGSTROM,direction.ravel()@g,atol=2e-7)
    np.testing.assert_allclose((gp-gm)/(2*step)*BOHR_TO_ANGSTROM,np.einsum('ijk,j->ik',h,direction.ravel()),atol=2e-6)


def test_saved_reflection_removes_odd_torsion_columns_without_new_geometry_perception():
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_architect.native_product_response import NativeProductResponse,native_response_symmetry_projector
    from matrix_chem.symmetry import SymmetryOperation
    x=np.array([[0.,0.,0.],[1.5,0.,0.],[2.,1.4,0.],[3.4,1.7,0.]])
    model=compile_zaff_seed_model(['C']*4,x)
    response=NativeProductResponse(model,x,degree=3,maximum_primitive_order=3,include_torsional_primitives=True)
    ops=[SymmetryOperation('E',tuple(map(tuple,np.eye(3))),tuple(range(1,5)),0.),
         SymmetryOperation('sigma',tuple(map(tuple,np.diag([1.,1.,-1.]))),tuple(range(1,5)),0.)]
    projector,representatives=native_response_symmetry_projector(response,ops)
    assert projector.shape[1]<projector.shape[0]
    for j in representatives:
        factors,_=response.terms[j]
        assert sum(response.primitives[i].kind=='dihedral' for i in factors)%2==0
    y=x.copy();y[3,2]=.04;mirror=y@np.diag([1.,1.,-1.])
    a=response.evaluate(y)[0]@projector;b=response.evaluate(mirror)[0]@projector
    np.testing.assert_allclose(a,b,atol=1e-12)


def test_asymmetric_out_of_plane_bank_must_be_closed_before_projecting():
    from types import SimpleNamespace
    from matrix_chem import Primitive
    from matrix_chem.symmetry import SymmetryOperation
    from matrix_architect.native_product_response import native_response_symmetry_projector
    angle=2*np.pi/3;rot=np.array([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
    response=SimpleNamespace(reference=np.array([[0.,0.,0.],[1.,0.,0.],[-.5,np.sqrt(.75),0.],[-.5,-np.sqrt(.75),0.]]),
        primitives=[Primitive('out_of_plane',(0,1,2,3))],terms=[((0,0),((0,1),(0,2),(0,3)))])
    op=SymmetryOperation('C3',tuple(map(tuple,rot)),(1,4,2,3),0.)
    with pytest.raises(ValueError,match='not symmetry closed'):
        native_response_symmetry_projector(response,[op])
