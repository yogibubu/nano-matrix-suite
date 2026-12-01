import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from matrix_architect.capture_batch import contact_pose_descriptors,inner_residual_window


def test_inner_window_has_exact_support_and_four_flat_derivatives():
    torch=pytest.importorskip('torch')
    r=torch.tensor([1.9,2.,2.5,2.6],dtype=torch.float64,requires_grad=True)
    y=inner_residual_window(r,2.,2.5)
    np.testing.assert_array_equal(y.detach(),[1.,1.,0.,0.])
    for _ in range(4):
        y=torch.autograd.grad(y.sum(),r,create_graph=True)[0]
        np.testing.assert_allclose(y.detach(),0.,atol=1e-8)
    with pytest.raises(ValueError):inner_residual_window(np.array([2.]),2.5,2.)


def test_contact_coordinates_separate_scan_radius_and_preserve_rigid_gauge():
    record=dict(angular_frame_atoms=[0,1,2,3,4],attachment_pairs=[[0,3],[1,4]])
    x=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.6,1.1,.8],[2.2,1.2,1.3]]])
    direction=x[0,3]/np.linalg.norm(x[0,3]);scan=x.copy();scan[:,3:]+=.23*direction
    a=contact_pose_descriptors(x,record);b=contact_pose_descriptors(scan,record)
    np.testing.assert_allclose(a[:,:5],b[:,:5],atol=1e-14)
    assert abs(a[0,5]-b[0,5])>1e-3
    rotation=Rotation.from_rotvec([.3,-.4,.2]).as_matrix()
    np.testing.assert_allclose(contact_pose_descriptors(x@rotation.T+[2.,-1.,.7],record),a,atol=1e-14)


def test_window_remains_a_probability_at_machine_precision_near_boundaries():
    t=np.r_[np.linspace(0,1,10001),1-np.logspace(-15,-1,500),np.logspace(-15,-1,500)]
    values=inner_residual_window(t+2.,2.,3.)
    assert np.all(values>=0.) and np.all(values<=1.)



def test_six_flat_derivatives_protect_outer_force_and_quartic_jets():
    torch=pytest.importorskip('torch')
    t=torch.tensor([0.,1.],dtype=torch.float64,requires_grad=True)
    y=inner_residual_window(t+2.,2.,3.,flat_order=6)
    np.testing.assert_array_equal(y.detach(),[1.,0.])
    for _ in range(6):
        y=torch.autograd.grad(y.sum(),t,create_graph=True)[0]
        np.testing.assert_allclose(y.detach(),0.,atol=1e-8)
    u=np.linspace(0.,1.,10001)
    v=inner_residual_window(u+2.,2.,3.,flat_order=6)
    assert np.all(v>=0.) and np.all(v<=1.) and np.all(np.diff(v)<=1e-14)
