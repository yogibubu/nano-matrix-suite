"""The native axial field is acquired before rotation, without extra probes."""
import numpy as np
import pytest
from matrix_architect.reduced_internal_protocol import shared_gradient_starting_field


def test_native_cubic_field_and_unfiltered_transport():
    f2=np.array([[3.,.2,.3],[.2,5.,.4],[.3,.4,7.]])
    f3=np.zeros((3,3,3));f3[0,0,0]=2.;f3[1,1,1]=-3.;f3[2,2,2]=1.
    from itertools import permutations
    for index,value in [((0,1,1),1.2),((1,0,0),-.9),((2,1,1),2.1)]:
        for p in set(permutations(index)):f3[p]=value
    force=np.array([1.e-4,-2.e-4,3.e-4])
    points=np.array([k*.01*e for e in np.eye(3) for k in (-2,-1,1,2)])
    gradients=np.array([force+f2@q+.5*np.einsum('ijk,j,k->i',f3,q,q)+.4*q**3 for q in points])
    m=np.array([[1.,.3,.4],[.2,1.,.2],[.1,.2,1.]])
    got=shared_gradient_starting_field(points,gradients,reference_gradient=force,displacement_to_mixed=m)
    np.testing.assert_allclose(got['f2_native'],f2,atol=1e-12)
    np.testing.assert_allclose(got['f3_native'],f3,atol=1e-10)
    target=np.einsum('ijk,ia,jb,kc->abc',f3,m,m,m)
    np.testing.assert_allclose(got['f3_mixed'],target,atol=1e-10)
    assert abs(got['f3_mixed'][0,1,2])>.1
    assert got['native_cubic_coefficients']==9


def test_missing_two_sided_stencil_is_rejected():
    with pytest.raises(ValueError,match='two-sided'):
        shared_gradient_starting_field([[.01],[.02]],[[1.],[2.]],reference_gradient=[0.])


def test_four_axial_gradients_supply_three_plus_one_not_two_plus_two_quartics():
    from itertools import permutations
    f2=np.eye(2)*3;f4=np.zeros((2,)*4)
    for p in set(permutations((0,0,0,1))):f4[p]=1.7
    for p in set(permutations((0,0,1,1))):f4[p]=9.2
    points=np.array([k*.01*e for e in np.eye(2)for k in(-2,-1,1,2)])
    gradients=np.array([f2@q+np.einsum('ijkl,j,k,l->i',f4,q,q,q)/6 for q in points])
    got=shared_gradient_starting_field(points,gradients,reference_gradient=np.zeros(2),include_axial_quartics=True)
    assert got['f4_native_axial'][0,0,0,1]==pytest.approx(1.7,abs=1e-9)
    assert got['f4_native_axial'][0,0,1,1]==0.
    np.testing.assert_allclose(got['f2_native'],f2,atol=1e-12)


def test_declared_LAM_axes_are_preserved_before_native_truncation():
    from matrix_architect.reduced_internal_protocol import preserve_declared_local_acquisition_axes
    local=np.array([[0.,0.],[.8,-.6],[.6,.8]])
    b=preserve_declared_local_acquisition_axes(np.eye(3),local,(1,2),protected_rows=np.eye(3)[:1])
    np.testing.assert_array_equal(b[:,1:],local)
    bad=local.copy();bad[0,0]=.1
    with pytest.raises(ValueError,match='protected'):
        preserve_declared_local_acquisition_axes(np.eye(3),bad,(1,2),protected_rows=np.eye(3)[:1])
