import numpy as np
import pytest
from matrix_trinity.multipolar_field import atomic_multipole_field


def test_quadrupole_recovers_the_far_field_of_independent_finite_charges():
    # Two positive charges and a negative central charge have zero q and mu.
    source=np.array([[.2,0,0],[-.2,0,0],[0,0,0]])
    theta=np.diag([.08,-.04,-.04])[None]
    errors=[]
    for distance in (4.,8.,16.):
        point=np.array([.3,.4,.8])*distance
        exact=atomic_multipole_field(point,source,[1.,1.,-2.],np.zeros((3,3)))
        expanded=atomic_multipole_field(point,[[0,0,0]],[0.],[[0,0,0]],theta)
        errors.append(np.linalg.norm(expanded-exact)/np.linalg.norm(exact))
    assert errors[1]<.26*errors[0]
    assert errors[2]<.26*errors[1]


def test_complex_fields_are_covariant_under_common_rotation_and_translation():
    q=np.array([.2j,-.2j]);mu=np.array([[1.,2j,3.],[.5j,0,1.]])
    theta=np.array([np.diag([1.,-.3,-.7]),np.diag([.2j,.3j,-.5j])])
    xyz=np.array([[1.,0,0],[-1.,0,0]]);probe=np.array([[2.,3.,5.],[0,2,4.]])
    rot=np.array([[0,0,1],[1,0,0],[0,1,0]]);shift=np.array([3.,-4.,2.])
    original=atomic_multipole_field(probe,xyz,q,mu,theta)
    transformed=atomic_multipole_field(probe@rot.T+shift,xyz@rot.T+shift,q,mu@rot.T,
                                      np.einsum('ia,nab,jb->nij',rot,theta,rot))
    np.testing.assert_allclose(transformed,original@rot.T,atol=2e-16)


def test_batched_frequency_axes_preserve_complex_linearity():
    factor=np.array([1.,2j,-.5+.2j]);q=np.array([1.,-1.]);mu=np.ones((2,3))
    xyz=np.array([[0,0,0],[1,1,1]]);probe=np.array([3.,4.,5.])
    base=atomic_multipole_field(probe,xyz,q,mu)
    result=atomic_multipole_field(probe,xyz,factor[:,None]*q,factor[:,None,None]*mu)
    np.testing.assert_allclose(result,factor[:,None]*base)


def test_singular_probes_and_nontraceless_quadrupoles_are_rejected():
    with pytest.raises(ValueError,match='coincides'):
        atomic_multipole_field([0,0,0],[[0,0,0]],[0.],[[0,0,0]])
    with pytest.raises(ValueError,match='traceless'):
        atomic_multipole_field([0,0,2],[[0,0,0]],[0.],[[0,0,0]],[np.eye(3)])


def test_ao_field_operator_is_the_adjoint_of_the_native_atomic_moment_map():
    from matrix_trinity.multipolar_field import induced_field_ao_operators
    from matrix_gfn2.multipole import cumulative_atomic_multipoles
    # Normalized s and p_x oscillator functions on one center.
    overlap=np.eye(2);first=np.zeros((3,2,2));first[0,0,1]=first[0,1,0]=1/np.sqrt(2)
    second=np.zeros((3,3,2,2))
    second[0,0]=np.diag([.5,1.5]);second[1,1]=second[2,2]=np.eye(2)*.5
    density=np.array([[.1+.2j,.03-.1j],[.03-.1j,-.1-.2j]])
    sites=np.array([[0.,0.,0.]]);probe=np.array([3.,4.,5.])
    real=cumulative_atomic_multipoles(density.real,overlap,first,second,sites,[0,0],[0.])
    imag=cumulative_atomic_multipoles(density.imag,overlap,first,second,sites,[0,0],[0.])
    for with_q in (False,True):
        operator=induced_field_ao_operators(probe,sites,overlap,first,second,[0,0],include_quadrupoles=with_q)
        q=real.charges+1j*imag.charges;mu=real.dipoles_bohr+1j*imag.dipoles_bohr
        theta=real.quadrupoles_bohr2+1j*imag.quadrupoles_bohr2 if with_q else None
        direct=atomic_multipole_field(probe,sites,q,mu,theta)
        np.testing.assert_allclose(np.einsum('ij,kij->k',density,operator),direct,atol=2e-16)
