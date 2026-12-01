"""Independent bisector geometry and boundary ownership checks."""
import numpy as np
from matrix_kinetics.vrc_tst import CanonicalVRC, PivotFacet, RigidFragment, contact_domain_owners


def test_contact_domains_follow_geometric_bisector_and_own_ties_once():
    facets=(PivotFacet((-1.,0.,0.),(0.,0.,0.),2.),
            PivotFacet((1.,0.,0.),(0.,0.,0.),2.))
    centers=np.array([[-.4,.7,0.],[.4,.7,0.],[0.,.7,0.]])
    rotations=np.broadcast_to(np.eye(3),(3,3,3))
    np.testing.assert_array_equal(contact_domain_owners(facets,centers,rotations),[0,1,0])


def test_same_surface_intersection_is_not_counted_on_both_contacts():
    fragment=RigidFragment([[-1.,0.,0.],[1.,0.,0.]],[1.,1.])
    atom=RigidFragment([[0.,0.,0.]],[1.])
    engine=CanonicalVRC(fragment,atom,lambda x:np.zeros(len(x)),potential_id='bisector',rotationally_invariant=True)
    facets=(PivotFacet((-1.,0.,0.),(0.,0.,0.),2.),
            PivotFacet((1.,0.,0.),(0.,0.,0.),2.))
    # The two spheres meet at x=0, y=sqrt(3), z=0.
    a=engine.surface_geometry(facets,0,np.array([[.5,1/6,.2,.3,.4]]))
    b=engine.surface_geometry(facets,1,np.array([[.5,1/3,.2,.3,.4]]))
    np.testing.assert_allclose(a[0],[[0.,np.sqrt(3),0.]],atol=1e-14)
    np.testing.assert_allclose(a[0],b[0],atol=1e-14)
    assert a[3][0] and not b[3][0]
