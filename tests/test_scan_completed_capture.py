import numpy as np

from matrix_architect.capture_batch import contact_pose_descriptors
from matrix_architect.contact_scan import ContactScanResponse
from matrix_architect.scan_completed_capture import ScanCompletedCaptureInteraction


def field_and_reference():
    n=np.array([.8,.4,np.sqrt(.2)])
    u=np.array([.2,.8,np.sqrt(.32)])
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],2.125*n,2.125*n+u])
    record=dict(angular_frame_atoms=[0,1,2,3,4])
    center=contact_pose_descriptors(x[None],dict(record,attachment_pairs=[[0,3]]))[0,:5]
    P=np.eye(5)[:,:4];R=np.array([2.,2.25,2.5])
    electronic=ContactScanResponse(R,R**2,2*R,np.broadcast_to([.1,.2,.3,.4],(3,4)),
                                   np.zeros(3,int),coordinate='R')
    restriction=ContactScanResponse(R,np.zeros(3),np.zeros(3),np.zeros((3,4)),
                                    np.zeros(3,int),coordinate='R')
    patch=dict(contact_atoms=[0,3],angular_support_radius=.5,
               radial_transition_width_angstrom=.125)
    owner=object.__new__(ScanCompletedCaptureInteraction)
    owner.record=record;owner.parent=lambda v:np.zeros(len(v));owner.completion=None
    owner.patches=[(patch,electronic,restriction,center,P)]
    return owner,x,n


def test_complete_scalar_reconstructs_reference_energy_and_radial_force():
    field,x,n=field_and_reference();h=1e-5
    assert abs(field(x[None])[0]-2.125**2)<1e-13
    plus=x.copy();minus=x.copy();plus[3:]+=h*n;minus[3:]-=h*n
    derivative=(field(plus[None])[0]-field(minus[None])[0])/(2*h)
    assert abs(derivative-2*2.125)<1e-8


def test_scan_support_preserves_parent_outside_and_at_radial_boundaries():
    field,x,n=field_and_reference()
    for radius in [1.99,2.,2.5,2.51]:
        geometry=x.copy();geometry[3:]+=(radius-2.125)*n
        assert abs(field(geometry[None])[0])<1e-14
    for radius in [2.,2.5]:
        plus=x.copy();minus=x.copy()
        plus[3:]+=(radius-2.125+1e-5)*n
        minus[3:]+=(radius-2.125-1e-5)*n
        assert abs((field(plus[None])[0]-field(minus[None])[0])/2e-5)<1e-10
