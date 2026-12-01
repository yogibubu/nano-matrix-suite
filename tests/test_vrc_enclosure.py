from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from matrix_kinetics.vrc_tst import RigidFragment,PivotFacet
from matrix_kinetics.vrc_enclosure import enclosed_capture_poses,capture_surface_encloses


def test_enclosure_uses_body_frames_and_is_invariant_to_common_rigid_motion():
    a=RigidFragment([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],[12.,1.,1.])
    b=RigidFragment([[0.,0.,-.5],[0.,0.,.5]],[1.,1.])
    binding=SimpleNamespace(fragments=(a,b),fragment_atoms=((1,2,3),(4,5)))
    x=np.vstack((a.coordinates_angstrom,b.coordinates_angstrom+[3.,0.,0.]))[None]
    poses=enclosed_capture_poses(binding,x)
    rotation=Rotation.from_rotvec([.2,-.3,.1]).as_matrix()
    moved=enclosed_capture_poses(binding,x@rotation.T+[2.,-1.,.4])
    np.testing.assert_allclose(poses[0],moved[0],atol=1e-14)
    large=(PivotFacet((0,0,0),(0,0,0),4.),)
    small=(PivotFacet((0,0,0),(0,0,0),2.5),)
    assert capture_surface_encloses(large,poses)
    assert capture_surface_encloses(large,moved)
    assert not capture_surface_encloses(small,poses)


def test_every_basin_must_be_enclosed_not_only_the_first_reference():
    a=RigidFragment([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],[12.,1.,1.])
    b=RigidFragment([[0.,0.,-.5],[0.,0.,.5]],[1.,1.])
    binding=SimpleNamespace(fragments=(a,b),fragment_atoms=((1,2,3),(4,5)))
    x=np.array([np.vstack((a.coordinates_angstrom,b.coordinates_angstrom+[r,0,0]))for r in [2.,3.7]])
    poses=enclosed_capture_poses(binding,x)
    assert not capture_surface_encloses((PivotFacet((0,0,0),(0,0,0),3.),),poses)
