import numpy as np
from scipy.spatial.transform import Rotation
from matrix_smith.fragment_response import relative_rigid_fragment_tangent_frames
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows


def test_relative_projector_covariance_and_common_motion_null_space():
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[3.,.5,.3],[3.8,.7,.4]])
    groups=((0,1,2),(3,4))
    f=relative_rigid_fragment_tangent_frames(x[None],groups)[0]
    assert f.shape==(5,15)
    np.testing.assert_allclose(f@f.T,np.eye(5),atol=2e-13)
    common=eckart_rigid_constraint_rows(x,np.ones(5))
    np.testing.assert_allclose(common@f.T,0.,atol=2e-13)
    r=Rotation.from_rotvec([.3,-.7,.2]).as_matrix()
    transformed=relative_rigid_fragment_tangent_frames((x@r.T+[2.,-1.,4.])[None],groups)[0]
    expected=f.reshape(5,5,3)@r.T
    expected=expected.reshape(5,15)
    np.testing.assert_allclose(transformed.T@transformed,expected.T@expected,atol=2e-13)


def test_two_atoms_have_one_relative_direction():
    x=np.array([[0.,0.,0.],[2.,.5,.3]])
    f=relative_rigid_fragment_tangent_frames(x[None],((0,),(1,)))[0]
    assert f.shape==(1,6)
    np.testing.assert_allclose(np.linalg.norm(f),1.,atol=1e-13)


def test_fixed_contact_radius_preserves_fragments_and_rigid_covariance():
    from matrix_smith.fragment_response import fixed_contact_radius_geometries
    x=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                 [3.,.5,.3],[3.8,.7,.4]]])
    mapped=fixed_contact_radius_geometries(x,[3,4],[0,3],2.5)
    np.testing.assert_allclose(np.linalg.norm(mapped[:,3]-mapped[:,0],axis=-1),2.5,atol=1e-14)
    np.testing.assert_allclose(mapped[:,4]-mapped[:,3],x[:,4]-x[:,3],atol=1e-14)
    np.testing.assert_array_equal(mapped[:,:3],x[:,:3])
    np.testing.assert_array_equal(mapped,fixed_contact_radius_geometries(x,[3,4],[3,0],2.5))
    r=Rotation.from_rotvec([.3,-.7,.2]).as_matrix()
    actual=fixed_contact_radius_geometries(x@r.T+[2.,-1.,4.],[3,4],[0,3],2.5)
    np.testing.assert_allclose(actual,mapped@r.T+[2.,-1.,4.],atol=2e-14)
