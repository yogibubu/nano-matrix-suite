import numpy as np
import pytest
from matrix_trinity.sparse_transverse_path import SparseTransverseHessians,geometric_transverse_frame


def test_matrix_log_interpolation_reproduces_knots_and_stays_positive():
    matrices=np.array([[[100.,12.],[12.,70.]],[[30.,-15.],[-15.,50.]],[[120.,20.],[20.,40.]]])
    field=SparseTransverseHessians([-1.,0.,1.],matrices)
    for x,m in zip([-1.,0.,1.],matrices):assert np.allclose(field.matrix(x),m,atol=1e-10)
    for x in np.linspace(-1.,1.,101):assert np.linalg.eigvalsh(field.matrix(x)).min()>0
    with pytest.raises(ValueError):field.matrix(1.01)
    with pytest.raises(ValueError):SparseTransverseHessians([0.,1.],[np.eye(2),-np.eye(2)])


def test_matrix_log_interpolation_is_covariant_under_constant_rotation():
    matrices=np.array([[[100.,12.],[12.,70.]],[[30.,-15.],[-15.,50.]],[[120.,20.],[20.,40.]]])
    theta=.37;r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    a=SparseTransverseHessians([-1.,0.,1.],matrices)
    b=SparseTransverseHessians([-1.,0.,1.],np.einsum('ia,nij,jb->nab',r,matrices,r))
    for x in [-.7,.2,.8]:assert np.allclose(b.matrix(x),r.T@a.matrix(x)@r,atol=1e-10)


def test_geometric_frame_is_transverse_and_orthonormal():
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    masses=np.array([12.,1.,1.,1.]);roots=np.sqrt(masses)[:,None]
    x=xyz-np.average(xyz,axis=0,weights=masses)
    rigid=np.column_stack([(roots*np.broadcast_to(a,xyz.shape)).ravel() for a in np.eye(3)]+
        [(roots*np.cross(np.broadcast_to(a,xyz.shape),x)).ravel() for a in np.eye(3)])
    u,_,_=np.linalg.svd(rigid,full_matrices=True);t=u[:,6];ref=u[:,7:]
    b,d=geometric_transverse_frame(xyz,masses,t,ref)
    assert np.allclose(b,ref,atol=1e-12)
    assert d['constraint_residual']<1e-12
    # A changed path tangent is allowed without any local Hessian information.
    t2=(t+.2*ref[:,0]);t2/=np.linalg.norm(t2)
    b,_=geometric_transverse_frame(xyz,masses,t2,ref)
    assert np.allclose(b.T@b,np.eye(5),atol=1e-12)
    assert np.max(abs(t2@b))<1e-12


def test_smooth_hessian_is_c1_and_recovers_prescribed_ts_slope():
    from matrix_trinity.sparse_transverse_path import SmoothSparseTransverseHessians
    matrices=np.array([[[100.,12.],[12.,70.]],[[30.,-15.],[-15.,50.]],[[120.,20.],[20.,40.]]])
    slope=np.array([[13.,-7.],[-7.,-11.]])
    f=SmoothSparseTransverseHessians([-1.,0.,1.],matrices,anchor_derivatives_cm2={0.:slope})
    assert np.allclose(f.derivative(0.),slope,atol=1e-10)
    for x,k in zip([-1.,0.,1.],matrices):assert np.allclose(f.matrix(x),k,atol=1e-10)
    assert np.allclose(f.derivative(-1e-7),f.derivative(1e-7),atol=2e-4)
    for x in np.linspace(-1.,1.,41):assert np.linalg.eigvalsh(f.matrix(x)).min()>0
    h=1e-5
    for x in [-.4,.2]:assert np.allclose(f.derivative(x),(f.matrix(x+h)-f.matrix(x-h))/(2*h),rtol=2e-8,atol=2e-7)


def test_smooth_covariance_and_degenerate_frechet_derivative():
    from matrix_trinity.sparse_transverse_path import SmoothSparseTransverseHessians
    k=np.array([np.eye(2)*100.,np.eye(2)*90.,[[70.,5.],[5.,130.]]]);slope=np.array([[4.,3.],[3.,-5.]])
    a=SmoothSparseTransverseHessians([-1.,0.,1.],k,anchor_derivatives_cm2={0.:slope})
    theta=.37;r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    b=SmoothSparseTransverseHessians([-1.,0.,1.],np.einsum('ia,nij,jb->nab',r,k,r),anchor_derivatives_cm2={0.:r.T@slope@r})
    assert np.allclose(a.derivative(0.),slope,atol=1e-10)
    for x in [-.7,.2,.8]:
        assert np.allclose(b.matrix(x),r.T@a.matrix(x)@r,atol=1e-10)
        assert np.allclose(b.derivative(x),r.T@a.derivative(x)@r,atol=1e-10)


def test_connection_removes_rotating_frame_artifact():
    from matrix_trinity.sparse_transverse_path import SmoothSparseTransverseHessians
    k=np.diag([100.,200.]);a=np.array([[0.,-2.],[2.,0.]])
    coordinate_derivative=-a@k+k@a
    f=SmoothSparseTransverseHessians([-1.,0.,1.],[k,k,k],anchor_derivatives_cm2={0.:coordinate_derivative})
    assert np.allclose(f.derivative(0.,connection=a),0.,atol=1e-10)
    coupling,w,_=f.effective_reactive_cubic(0.,reaction_length=.1,connection=a)
    assert np.allclose(coupling,0.,atol=1e-12)
    with pytest.raises(ValueError):f.derivative(0.,connection=np.eye(2))


def test_modal_directional_slope_includes_kinetic_metric():
    from matrix_trinity.sparse_transverse_path import modal_dynamical_hessian_slope
    w=np.array([800.,1200.]);h=np.diag([-800.,1200.]);direction=np.array([.3,-.2])
    c=np.ones((2,2,2))*30.;g=np.zeros_like(c);g[:,:,0]=[[2.,3.],[3.,-4.]]
    slope=modal_dynamical_hessian_slope(w,h,c,g,direction)
    def matrix(s):
        metric=np.diag(w)+s*np.einsum('ijk,k->ij',g,direction)
        ev,u=np.linalg.eigh(metric);root=(u*np.sqrt(ev))@u.T
        return root@(h+s*np.einsum('ijk,k->ij',c,direction))@root
    delta=1e-5
    assert np.allclose(slope,(matrix(delta)-matrix(-delta))/(2*delta),rtol=1e-8,atol=2e-5)
    without=modal_dynamical_hessian_slope(w,h,c,np.zeros_like(g),direction)
    assert np.linalg.norm(slope-without)>1.


def test_effective_cubic_has_reaction_normal_coordinate_scaling():
    from matrix_trinity.sparse_transverse_path import SmoothSparseTransverseHessians
    k=np.diag([1000.**2,1500.**2]);slope=np.diag([3000.,-6000.]);length=.2
    field=SmoothSparseTransverseHessians([-1.,0.,1.],[k-slope,k,k+slope],anchor_derivatives_cm2={0.:slope})
    c,w,u=field.effective_reactive_cubic(0.,reaction_length=length)
    assert np.allclose(c,np.diag([length*3.,-length*4.]),atol=1e-10)
