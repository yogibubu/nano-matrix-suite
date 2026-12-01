"""Shared-tangent harmonic replacement without changing low-level tensors."""
import numpy as np
import pytest

from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.dual_level import with_cartesian_harmonic_field


def source_field():
    return SonicVPT2Input(np.diag([1.,2.]),np.ones((2,)*3),np.ones((2,)*4),
        np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4),7.,'semidiagonal')


def test_only_quadratic_potential_is_replaced():
    source=source_field()
    jacobian=np.eye(6)[:,:2]
    hessian=np.diag([3.,4.,1.,1.,1.,1.])
    combined=with_cartesian_harmonic_field(source,hessian,jacobian)
    np.testing.assert_allclose(combined.harmonic_sonic,np.diag([3.,4.]))
    np.testing.assert_array_equal(source.harmonic_sonic,np.diag([1.,2.]))
    for name in ('cubic_sonic','quartic_sonic','metric_sonic','metric_first_sonic','metric_second_sonic'):
        assert getattr(combined,name) is getattr(source,name)
    assert combined.pseudopotential_cm==7.
    assert combined.quartic_coverage=='semidiagonal'


def test_projection_is_covariant_under_rigid_rotation_and_atom_permutation():
    rng=np.random.default_rng(924)
    jacobian=np.linalg.qr(rng.normal(size=(6,2)))[0]
    a=rng.normal(size=(6,6));hessian=a.T@a+np.eye(6)
    rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
    transform=np.kron(np.array([[0.,1.],[1.,0.]]),rotation)
    original=with_cartesian_harmonic_field(source_field(),hessian,jacobian)
    moved=with_cartesian_harmonic_field(source_field(),transform@hessian@transform.T,transform@jacobian)
    np.testing.assert_allclose(moved.harmonic_sonic,original.harmonic_sonic,atol=1e-13)


@pytest.mark.parametrize('case',['asymmetric','nonminimum','rank','nonfinite'])
def test_invalid_harmonic_replacement_is_rejected(case):
    hessian=np.eye(6);jacobian=np.eye(6)[:,:2]
    if case=='asymmetric': hessian[0,1]=.1
    if case=='nonminimum': hessian[0,0]=-1.
    if case=='rank': jacobian[:,1]=jacobian[:,0]
    if case=='nonfinite': hessian[0,0]=np.nan
    with pytest.raises(ValueError):
        with_cartesian_harmonic_field(source_field(),hessian,jacobian)


def test_selected_invariant_sector_preserves_the_other_harmonic_block():
    source=source_field()
    result=with_cartesian_harmonic_field(source,np.diag([3.,4.,1.,1.,1.,1.]),
        np.eye(6)[:,:2],harmonic_projector=np.diag([1.,0.]))
    np.testing.assert_array_equal(result.harmonic_sonic,np.diag([3.,2.]))
    assert result.cubic_sonic is source.cubic_sonic
    assert result.quartic_sonic is source.quartic_sonic


def test_selector_rejects_nonreducing_sector_and_nonprojector():
    hessian=np.eye(6);hessian[:2,:2]=[[3.,.1],[.1,4.]]
    with pytest.raises(ValueError,match='reduce'):
        with_cartesian_harmonic_field(source_field(),hessian,np.eye(6)[:,:2],
            harmonic_projector=np.diag([1.,0.]))
    with pytest.raises(ValueError,match='projector'):
        with_cartesian_harmonic_field(source_field(),np.eye(6),np.eye(6)[:,:2],
            harmonic_projector=np.diag([.5,0.]))


def test_geometric_in_plane_projector_is_rotation_covariant():
    from matrix_trinity.dual_level import planar_mode_projector
    geometry=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    masses=np.array([1.,2.,3.]);jacobian=np.eye(9)[:,:3]
    projector,report=planar_mode_projector(geometry,masses,jacobian,np.eye(3))
    np.testing.assert_array_equal(projector,np.diag([1.,1.,0.]))
    assert report['in_plane_dimension']==2 and report['out_of_plane_dimension']==1
    rotation=np.linalg.qr(np.random.default_rng(19).normal(size=(3,3)))[0]
    moved,_=planar_mode_projector(geometry@rotation.T,masses,
        np.kron(np.eye(3),rotation)@jacobian,np.eye(3))
    np.testing.assert_allclose(moved,projector,atol=1e-14)


def test_planar_sector_rejects_nonplanar_and_linear_geometries():
    from matrix_trinity.dual_level import planar_mode_projector
    for geometry in (np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),
                     np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[3.,0.,0.]])):
        with pytest.raises(ValueError):
            planar_mode_projector(geometry,np.ones(4),np.eye(12)[:,:3],np.eye(3))


def test_sector_selection_cannot_split_a_nonabelian_multiplet():
    actions=[]
    for k in range(3):
        angle=2*np.pi*k/3
        r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        actions.extend((r,r@np.diag([1.,-1.])))
    source=SonicVPT2Input(np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4),
        np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4),0.)
    with pytest.raises(ValueError,match='common group'):
        with_cartesian_harmonic_field(source,3*np.eye(6),np.eye(6)[:,:2],
            harmonic_projector=np.diag([1.,0.]),symmetry_actions=actions)
