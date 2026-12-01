"""Exact-kernel compatibility references; these do not qualify an HDC closure."""
import numpy as np
import pytest
from scipy.linalg import block_diag

from matrix_trinity.collective_kernel import CollectiveResolventKernel


def fixture(p,q,seed=7):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(p+q,p+q))+1j*rng.normal(size=(p+q,p+q))
    h=(x+x.conj().T)/2
    return h,CollectiveResolventKernel(h[:p,:p],h[p:,p:],h[p:,:p],coordinate_id='shared')


@pytest.mark.parametrize('p,q',[(1,1),(1,2),(2,3)])
def test_common_resolvent_reconstruction(p,q):
    h,k=fixture(p,q); z=.3+.8j
    expected=np.linalg.solve(z*np.eye(p+q)-h,np.eye(p+q))
    np.testing.assert_allclose(k.resolvent(z),expected,atol=2e-14)
    np.testing.assert_allclose(k.resolvent(z).conj().T,k.resolvent(z.conjugate()),atol=2e-14)


def test_two_energy_metric_is_self_energy_divided_difference():
    _,k=fixture(2,3);z=.2+.7j;w=-.4-.8j
    expected=np.eye(2)-(k.self_energy(z)-k.self_energy(w))/(z-w)
    np.testing.assert_allclose(k.metric(z,w),expected,atol=3e-14)
    np.testing.assert_allclose(k.metric(z,z),np.eye(2)-k.self_energy_derivative(z),atol=3e-14)
    np.testing.assert_allclose(k.property_vertex(z,w,np.eye(5)),k.metric(z,w),atol=3e-14)


def test_arbitrary_tensor_vertex_matches_full_double_resolvent():
    h,k=fixture(2,3);rng=np.random.default_rng(12);z=.2+.7j;w=-.4-.8j
    o=rng.normal(size=(2,3,5,5))+1j*rng.normal(size=(2,3,5,5))
    rz=np.linalg.inv(z*np.eye(5)-h);rw=np.linalg.inv(w*np.eye(5)-h)
    expected=(rz@o@rw)[...,:2,:2]
    np.testing.assert_allclose(k.projected_double_resolvent(z,w,o),expected,atol=3e-14)
    dagger=o.conj().swapaxes(-1,-2)
    np.testing.assert_allclose(k.property_vertex(z,w,o).conj().swapaxes(-1,-2),
        k.property_vertex(w.conjugate(),z.conjugate(),dagger),atol=3e-14)


def test_vertex_is_common_field_derivative_not_independent_property_filter():
    h,k=fixture(2,3);rng=np.random.default_rng(15);z=.2+.7j;step=1e-5
    o=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5));o=(o+o.conj().T)/2
    fields=[]
    for sign in [1,-1]:
        hp=h+sign*step*o
        kp=CollectiveResolventKernel(hp[:2,:2],hp[2:,2:],hp[2:,:2],coordinate_id='shared')
        fields.append(kp.a+kp.self_energy(z))
    np.testing.assert_allclose((fields[0]-fields[1])/(2*step),k.property_vertex(z,z,o),atol=3e-8)


def test_metric_normalization_orthogonality_and_physical_transition_amplitudes():
    h,k=fixture(1,2,seed=23);energies,vectors=np.linalg.eigh(h)
    rng=np.random.default_rng(8);o=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
    for i,ei in enumerate(energies):
        ui=vectors[:1,i]
        np.testing.assert_allclose(k.lift(ei)@ui,vectors[:,i],atol=2e-13)
        np.testing.assert_allclose(ui.conj()@k.metric(ei,ei)@ui,1.,atol=2e-13)
        for j,ej in enumerate(energies):
            uj=vectors[:1,j]
            np.testing.assert_allclose(uj.conj()@k.metric(ej,ei)@ui,float(i==j),atol=2e-13)
            moment=uj.conj()@k.property_vertex(ej,ei,o)@ui
            np.testing.assert_allclose(moment,vectors[:,j].conj()@o@vectors[:,i],atol=3e-13)


def test_shared_partner_path_survives_without_a_direct_reference_coupling():
    k=CollectiveResolventKernel([[0]],[[2,.3],[.3,5]],[[.4],[0]],coordinate_id='shared')
    z=.4+.6j
    assert abs(k.lift(z)[2,0])>1e-3
    h=np.array([[0.,.4,0],[.4,2.,.3],[0,.3,5.]])
    np.testing.assert_allclose(k.resolvent(z),np.linalg.inv(z*np.eye(3)-h),atol=3e-14)


def test_basis_covariance_and_budget():
    h,k=fixture(2,3);rng=np.random.default_rng(4)
    p,_=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))
    q,_=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
    rotation=block_diag(p,q);hr=rotation.conj().T@h@rotation
    kr=CollectiveResolventKernel(hr[:2,:2],hr[2:,2:],hr[2:,:2],coordinate_id='rotated')
    z=.2+.7j
    np.testing.assert_allclose(kr.self_energy(z),p.conj().T@k.self_energy(z)@p,atol=3e-14)
    np.testing.assert_allclose(kr.resolvent(z),rotation.conj().T@k.resolvent(z)@rotation,atol=3e-14)
    with pytest.raises(MemoryError):
        CollectiveResolventKernel([[0]],[[1]],[[.1]],coordinate_id='shared',maximum_workspace_bytes=1)
