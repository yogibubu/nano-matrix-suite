"""Inverse transport must follow actual harmonic permutations and modal axes."""
from itertools import permutations
import numpy as np
from matrix_trinity.coordinate_gauge import inverse_internal_coordinate_connection,transport_sonic_field_second_order,transport_sonic_property_second_order
from matrix_trinity.curvilinear_rechart import rechart_rectilinear_field,rechart_property_derivatives,_symmetric_inputs
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM


def test_inverse_transport_keeps_the_actual_permuted_harmonic_frame():
    rng=np.random.default_rng(341);n=3;w=np.array([1000.00001,1000.,1650.])
    gamma=np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    c=rng.normal(size=(n,)*3)*4;c=sum(c.transpose(p) for p in permutations(range(3)))/6
    q=rng.normal(size=(n,)*4)*.4;q=sum(q.transpose(p) for p in permutations(range(4)))/24
    source=SonicVPT2Input(np.diag((w/HESSIAN_EIGENVALUE_TO_CM)**2),c*gamma[:,None,None]*gamma[None,:,None]*gamma[None,None,:]/CM_PER_HARTREE,q*gamma[:,None,None,None]*gamma[None,:,None,None]*gamma[None,None,:,None]*gamma[None,None,None,:]/CM_PER_HARTREE,np.eye(n),np.zeros_like(c),np.zeros_like(q),0.,quartic_coverage='semidiagonal')
    b=rng.normal(size=(n,)*3)*.002;b=(b+b.swapaxes(1,2))/2
    t=_symmetric_inputs(rng.normal(size=(n,)*4)*.001)
    internal,detail=rechart_rectilinear_field(source,b,t)
    native=_modalize_sonic_field(internal);reference=_modalize_sonic_field(source)
    assert np.max(abs(native[1]-np.eye(n)))>.5
    connection=inverse_internal_coordinate_connection(b,t,native[1],native[0],reference[1])
    recovered=_modalize_sonic_field(transport_sonic_field_second_order(internal,connection))
    for actual,expected in zip(recovered[2:],reference[2:]):np.testing.assert_allclose(actual,expected,atol=2e-10,rtol=1e-10)
    first=rng.normal(size=(6,n));second=rng.normal(size=(6,n,n));second=(second+second.swapaxes(1,2))/2
    third=np.stack([_symmetric_inputs(rng.normal(size=(n,)*4))[0] for _ in range(6)])
    # Build explicitly symmetric third derivatives independent of coordinate jets.
    third=sum(third.transpose((0,)+tuple(i+1 for i in p)) for p in permutations(range(3)))/6
    physical=(first,second,third)
    pulled=rechart_property_derivatives(*physical,detail['inverse_second'],detail['inverse_third'])
    def modal_properties(tensors,modal):
        g=np.sqrt(modal[0]*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM;D=modal[1]/g[None,:]
        return (np.einsum('ai,ij->aj',tensors[0],D),np.einsum('aij,ik,jl->akl',tensors[1],D,D),np.einsum('aijk,il,jm,kn->almn',tensors[2],D,D,D))
    returned=transport_sonic_property_second_order(SonicPropertyDerivatives(*modal_properties(pulled,native)),connection)
    for actual,expected in zip((returned.first,returned.second,returned.third),modal_properties(physical,reference)):np.testing.assert_allclose(actual,expected,atol=2e-10,rtol=1e-10)
